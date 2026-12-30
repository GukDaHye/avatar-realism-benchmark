#!/usr/bin/env python3
"""Known-answer tests of the tee metrics. H200, CPU: render-python tests/overfit_tee/test_tee_metrics.py [--out-json f] [--group name]

Each group builds inputs whose correct answer is known by construction. Groups run as parallel processes.
The ink group also needs outputs/overfit_tee/verify_smoke/smoke_tee.blend (build_smoke_tee.py).
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GROUPS = ["clipping", "exposure", "ink", "seam", "airgap", "hygiene", "files"]
results = {}


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}


def shell(b, lo=0.80, hi=1.30, joints=("hips", "spine_1", "spine_2", "spine_3")):
    """Trunk skin as quads -> triangles: an ideal garment when offset along the normals."""
    m = np.isin(b.dom, [b.joint_names.index(n) for n in joints]) & (b.v[:, 2] > lo) & (b.v[:, 2] < hi)
    q = b.quads[m[b.quads].all(1)]
    return q, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def clipping():
    b = tc.body()
    q, t = shell(b)
    used = np.unique(q)
    run = lambda off: vm.clipping(b, b.v + b.n * np.broadcast_to(off, len(b.v))[:, None], t)
    r = run(0.006)
    check("clipping: +6 mm shell is 0 %, below the 0.05 % limit", r["clipping_pct"] == 0 and r["coverage_band_vertices"] > 1000, r["clipping_pct"])
    r = run(-0.005)
    check("clipping: -5 mm shell is almost completely penetrating", r["clipping_pct"] > 80, r["clipping_pct"])
    front = b.v[used][np.argmin(b.v[used][:, 1] + 10 * abs(b.v[used][:, 2] - 1.02))]
    for radius, label in ((0.05, "patch"), (0.012, "tiny patch")):
        hole = np.linalg.norm(b.v - front, axis=1) < radius
        want = 100 * np.isin(used, np.flatnonzero(hole)).sum() / len(used)
        r = run(np.where(hole, -0.005, 0.006))
        check(f"clipping: {label} pushed in is found and exceeds 0.05 %", r["clipping_pct"] > 0.05 and abs(r["clipping_pct"] - want) < 0.4 * want + 0.05,
              {"measured": r["clipping_pct"], "constructed": round(want, 4), "vertices": r["penetrating_vertices"]})


def exposure():
    img, mask = np.full((200, 200, 3), 190), np.zeros((200, 200, 3), int)
    mask[50:150, 50:150] = 255                      # 10,000 garment pixels
    check("blowout: no clipped pixel is 0 %", tm.image_exposure(img, mask)["clipped_white_pct"] == 0, 0)
    img[50:53, 50:150] = 252                        # 300 of them clipped
    img[:20] = 255                                  # clipped background must not count
    r = tm.image_exposure(img, mask)
    check("blowout: 300 of 10,000 garment pixels is 3 %, background ignored", r["clipped_white_pct"] == 3.0, r)
    img[50:150, 50:150] = [255, 255, 240]           # a yellow highlight is not clipped white
    check("blowout: needs all three channels >= 250", tm.image_exposure(img, mask)["clipped_white_pct"] == 0, 0)

    b = tc.body()
    q, t = shell(b)
    v = b.v + 0.01 * b.n
    for value, want in ((0.86, True), (0.95, False)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        vm.image_pixels.__defaults__[0].clear()
        im = bpy.data.images.new("white", 64, 64)
        im.pixels.foreach_set(np.tile(np.array([value, value, value, 1], np.float32), 64 * 64))
        m = bpy.data.materials.new("cloth")
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.image = im
        m.node_tree.links.new(n.outputs[0], tc.principled("cloth").inputs["Base Color"])
        r = tm.colour_metrics(b, v, t, np.array(["cloth"] * len(t)), np.random.default_rng(0).random((len(t), 3, 2)))
        check(f"albedo: texture of sRGB {value} is measured as {value}", abs(r["albedo_white_srgb_max"] - value) < 0.004 and (r["albedo_white_srgb_max"] <= 0.88) == want, r["albedo_white_srgb_max"])


def ink():
    from PIL import Image, ImageDraw, ImageFont
    b = tc.body()
    obs = tc.open_tee(f"{ROOT}/outputs/overfit_tee/verify_smoke/smoke_tee.blend")
    v, t, mats, uvs = gc.garment_arrays(obs)
    m = lambda: tm.colour_metrics(b, v, t, mats, uvs)
    r = m()
    check("back ink: clean back with black text on the front is 0 %", r["mode1_back_dark_ink_bleed_pct"] == 0 and r["back_ghosting_pct"] == 0, r)
    im = tc.principled(mats[0]).inputs["Base Color"].links[0].from_node.image
    clean = vm.image_pixels(im).copy()
    h, w = clean.shape[:2]
    font = ImageFont.truetype(f"{tc.GB}/envs/render/fonts/Ubuntu-B.ttf", w // 9)
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    for k, line in enumerate(("Creativity", "doesn't", "sleep")):
        d.text((w // 2, int(h * (0.64 + 0.10 * k))), line, font=font, fill=255, anchor="mm")   # lower half of the image = back island
    text = np.asarray(layer.transpose(Image.FLIP_LEFT_RIGHT))[::-1, :, None] / 255.0            # mirrored; Blender rows start at the bottom
    cache = vm.image_pixels.__defaults__[0]
    for name, value, key, lo, hi in (("black mirrored text", 0.05, "mode1_back_dark_ink_bleed_pct", 5, 40), ("faint ghost of the text", 0.74, "back_ghosting_pct", 5, 40)):
        px = clean.copy()
        px[..., :3] = clean[..., :3] * (1 - text) + value * text
        cache[im.name] = px
        r = m()
        check(f"back ink: {name} seeded on the back is found (> 5 %)", lo < r[key] < hi, r)
    check("back ink: the faint ghost stays out of the dark-ink number", r["mode1_back_dark_ink_bleed_pct"] == 0, r["mode1_back_dark_ink_bleed_pct"])
    px = clean.copy()
    dot = np.hypot(*(np.mgrid[0:h, 0:w] - np.array([h * 0.25, w * 0.5])[:, None, None])) < w * 0.012
    px[dot, :3] = 0.05
    cache[im.name] = px
    r = m()
    check("back ink: one small dot already exceeds the 0.05 % limit", 0.05 < r["mode1_back_dark_ink_bleed_pct"] < 1, r["mode1_back_dark_ink_bleed_pct"])


def seam():
    b = tc.body()
    arms = np.isin(b.dom, [i for i, n in enumerate(b.joint_names) if "hand" in n or n in ("neck", "head")])
    q = b.quads[(~arms & (b.v[:, 2] > 0.5))[b.quads].all(1)]
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    v = b.v + 0.006 * b.n
    p, _, k = vm.surface_samples(v, t, np.zeros((len(t), 3, 2)))
    front = (b.n[t[k]].mean(1)[:, 1] < 0)[:, None]
    white = np.array([87.0, 0, 1])
    check("side seam: uniform white is 0", vm.side_seam(b, v, t, p, np.tile(white, (len(p), 1)))["side_seam_delta_e"] == 0, 0)
    for other in ([84.0, 0, 1], [80.0, 1, 5]):
        true = float(vm.delta_e_2000(white, np.array(other)))
        got = vm.side_seam(b, v, t, p, np.where(front, white, np.array(other)))["side_seam_delta_e"]
        check(f"side seam: front/back difference of {true:.2f} is measured", abs(got - true) < 0.1 * true, {"measured": got, "constructed": round(true, 3)})


def airgap():
    b, lm = tc.body(), tc.landmarks()
    q, t = shell(b, 0.80, 1.34)
    for mm in (5, 20):
        r = tm.airgap(b, lm, b.v + mm / 1000 * b.n, t, 20_000)
        check(f"air gap: {mm} mm shell", all(abs(r[f"{z}_p50"] - mm) < 0.06 * mm + 0.2 for z in ("chest", "waist", "back")) and r["min_clearance_mm"] > 0, {k: r[k] for k in ("chest_p50", "waist_p50", "back_p50", "min_clearance_mm")})
    r = tm.airgap(b, lm, b.v - 0.004 * b.n, t, 20_000)
    check("air gap: a shell inside the skin is negative", r["min_clearance_mm"] < -3 and r["cloth_samples_inside_body_pct"] > 95, r["min_clearance_mm"])
    n = len(b.v)
    r = tm.airgap(b, lm, np.concatenate([b.v + 0.02 * b.n, b.v + 0.03 * b.n]), np.concatenate([t, t + n]), 20_000)
    check("air gap: only the inner of two layers (20 and 30 mm) counts", abs(r["waist_p50"] - 20) < 1.4, r["waist_p50"])


def hygiene():
    with tempfile.TemporaryDirectory() as d:
        for p in ("home/.cache", "home/garment-tee-bench/x", "home/hair-bench-v2", "tmp", "inputs/a"):
            os.makedirs(f"{d}/{p}")
        open(f"{d}/home/.bashrc", "w").close()
        empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        json.dump({"home_tree": [".cache", ".bashrc"], "sha256": {".bashrc": empty}, "own_files_in_tmp": [], "own_files_in_var_tmp": []}, open(f"{d}/b.json", "w"))
        iso = lambda: tm.isolation(f"{d}/home", baseline=f"{d}/b.json", tmp_roots=(f"{d}/tmp",))[0]
        seq = {"clean": iso()}
        os.makedirs(f"{d}/home/hair-bench-v3/new")
        open(f"{d}/home/hair-bench-v2/file", "w").close()
        open(f"{d}/tmp/gpu_hair.lock", "w").close()
        open(f"{d}/tmp/gpu_tee.lock", "w").close()
        seq["hair-bench activity and both locks"] = iso()
        os.makedirs(f"{d}/home/.cache/huggingface")
        seq["new home cache"] = iso()
        os.rmdir(f"{d}/home/.cache/huggingface")
        open(f"{d}/tmp/stray", "w").close()
        seq["stray temp file"] = iso()
        os.remove(f"{d}/tmp/stray")
        open(f"{d}/home/.bashrc", "w").write("x")
        seq["edited .bashrc"] = iso()
        check("isolation: ignores hair-bench*, finds everything else", list(seq.values()) == [True, True, False, False, False], seq)
        check("isolation: a missing baseline is not clean", not tm.isolation(f"{d}/home", baseline=f"{d}/none.json", tmp_roots=())[0], False)
        n0 = vm.temp_residuals(f"{d}/inputs")[0]
        open(f"{d}/inputs/a/photo.png", "w").close()
        check("temp input residuals are counted", (n0, vm.temp_residuals(f"{d}/inputs")[0]) == (0, 1), [n0, 1])

        policy = json.load(open(f"{ROOT}/specs/overfit_tee/contract.json"))["license_policy"]
        audit = lambda x=None: tm.license_audit(policy, x or {}, d)
        sp = f"{d}/envs/a/lib/site-packages"
        os.makedirs(f"{sp}/numpy"), os.makedirs(f"{sp}/RobustSkinWeightsTransferCode")
        ok = [audit()[0], audit({"licenses": [{"name": "rin-23/RobustSkinWeightsTransferCode", "license": "MIT"}]})[0]]
        bad = [audit({"licenses": [{"name": "sentfromspacevr/robust-weight-transfer", "license": "GPL-3.0"}]})[0], audit({"loaded_modules": ["cubvh.api"]})[0],
               audit({"licenses": [{"name": "x", "license": "CC BY-NC-4.0"}]})[0]]
        for p in (f"{sp}/nvdiffrast", f"{d}/cache/hf/hub/models--briaai--RMBG-2.0", f"{sp}/igl/_copyleft_cgal.so"):
            os.makedirs(p)
            bad.append(audit()[0])
            os.rmdir(p)
        check("licence audit: allowed names pass, every banned route is found", ok == [True, True] and bad == [False] * 6, {"allowed": ok, "banned": bad})
    import vram_monitor_tee as vr
    R, H = vr.ROOT, "/home/higgs/hair-bench-v2"
    got = [vr.belongs(R + "/repo", "/usr/bin/python3", []), vr.belongs("/", R + "/envs/render/bin/python3.13", []), vr.belongs("/", "/usr/bin/python3", ["python3", R + "/x.py"]),
           vr.belongs(H, H + "/envs/a/bin/python", ["python"]), vr.belongs(H, H + "/envs/a/bin/python", ["python", "--compare", R + "/x"]), vr.belongs("/home/higgs/garment-tee-bench-old", "/usr/bin/python3", [])]
    check("VRAM: own and foreign processes are told apart", got == [True, True, True, False, False, False], got)


def files():
    with tempfile.TemporaryDirectory() as d:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add()
        bpy.ops.object.armature_add()
        ob, arm = bpy.data.objects["Sphere"], bpy.data.objects["Armature"]
        ob.parent = arm
        ob.modifiers.new("a", "ARMATURE").object = arm
        ob.vertex_groups.new(name="Bone").add(range(len(ob.data.vertices)), 1.0, "REPLACE")
        bpy.ops.export_scene.gltf(filepath=f"{d}/plain.glb")
        subprocess.run([f"{tc.GB}/tools/bin/draco-glb", "encode", f"{d}/plain.glb", f"{d}/draco.glb"], check=True, stdout=subprocess.DEVNULL)
        check("Draco flag: plain and compressed files are told apart", (tc.is_draco(f"{d}/plain.glb"), tc.is_draco(f"{d}/draco.glb")) == (False, True), [False, True])
        n = {}
        for k in ("plain", "draco"):
            obs = tc.open_tee(f"{d}/{k}.glb")
            helper = len([o for o in bpy.data.objects if o.type == "MESH"]) - len(obs)
            n[k] = [len(obs), sum(len(o.data.polygons) for o in obs), helper, bpy.context.scene.frame_current]
        check("skinned GLB: bone-shape helper is not counted as garment, frame 0, Draco reads the same", n["plain"] == n["draco"] and n["plain"][0] == 1 and n["plain"][2] >= 1 and n["plain"][3] == 0, n)


def run_group(name, out):
    globals()[name]()
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


def main():
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    if arg("--group"):
        return run_group(arg("--group"), arg("--out-json"))
    merged, broken = {}, []
    with tempfile.TemporaryDirectory() as d:
        jobs = {g: subprocess.Popen([sys.executable, os.path.abspath(__file__), "--group", g, "--out-json", f"{d}/{g}.json"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for g in GROUPS}
        for g, p in jobs.items():
            log = p.communicate()[0]
            if p.returncode or not os.path.isfile(f"{d}/{g}.json"):
                broken.append(g)
                print(f"group {g} crashed:\n{log[-1500:]}")
            else:
                merged.update(json.load(open(f"{d}/{g}.json")))
    failed = [k for k, r in merged.items() if not r["ok"]]
    for k, r in merged.items():
        print("ok   " if r["ok"] else "FAIL ", k, r["value"])
    if arg("--out-json"):
        with open(arg("--out-json"), "w") as f:
            json.dump({"passed": len(merged) - len(failed), "total": len(merged), "failed": failed, "crashed_groups": broken, "checks": merged}, f, indent=1)
    print(f"{len(merged) - len(failed)}/{len(merged)} checks ok, {len(broken)} groups crashed")
    sys.exit(bool(failed or broken))


if __name__ == "__main__":
    if "--group" in sys.argv:
        sys.path.insert(0, os.path.join(ROOT, "scripts", "overfit_tee", "remote"))
        import bpy  # noqa: E402
        import numpy as np  # noqa: E402
        import tee_common as tc  # noqa: E402
        import verify_tee_metrics as tm  # noqa: E402
        from tee_common import gc, vm  # noqa: E402
    main()
