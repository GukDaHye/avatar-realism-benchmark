#!/usr/bin/env python3
"""Known-answer tests of the multi-layer metrics. H200, CPU: render-python tests/multi_layer/test_ml_metrics.py [--out-json f] [--group name]

Each group builds inputs whose correct answer is known by construction. Groups run as parallel processes.
Most groups also need outputs/multi_layer/verify_smoke/ (build_smoke_outfit.py).
"""
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SMOKE = f"{ROOT}/outputs/multi_layer/verify_smoke"
GROUPS = ["armpit", "body", "poke_web", "poke_dense", "poke_file", "order", "rim", "masks", "licence", "hygiene", "files", "pictures"]
LIMIT = 0.05
results = {}


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}


def raises(f):
    try:
        f()
    except SystemExit as e:
        return str(e)
    return None


def shell(b, lo, hi, joints=("hips", "spine_1", "spine_2", "spine_3")):
    m = np.isin(b.dom, [b.joint_names.index(n) for n in joints]) & (b.v[:, 2] > lo) & (b.v[:, 2] < hi)
    q = b.quads[m[b.quads].all(1)]
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def smoke(kind):
    out = {}
    for k in mc.LAYERS:
        v, t, _, _ = gc.garment_arrays(mc.open_layer(f"{SMOKE}/smoke_{k}.{kind}"))
        out[k] = (v.astype(float), t)
    return out


def body():
    b = mc.body()
    t = shell(b, 0.80, 1.30)
    used = np.unique(t)
    run = lambda off: mm.body_penetration(b, b.v + b.n * np.broadcast_to(off, len(b.v))[:, None], t, None)["penetration_pct"]
    r = run(0.006)
    check("body: +6 mm shell is 0 %", r == 0, r)
    front = b.v[used][np.argmin(b.v[used][:, 1] + 10 * abs(b.v[used][:, 2] - 1.02))]
    for radius, label in ((0.05, "patch"), (0.012, "tiny patch")):
        hole = np.linalg.norm(b.v - front, axis=1) < radius
        want, r = 100 * np.isin(used, np.flatnonzero(hole)).sum() / len(used), run(np.where(hole, -0.005, 0.006))
        check(f"body: {label} pushed 5 mm in is found and exceeds {LIMIT} %", r > LIMIT and abs(r - want) < 0.4 * want + 0.05, {"measured": r, "constructed": round(want, 4)})
    r = run(-0.005)
    check("body: a shell inside the skin is almost completely penetrating", r > 80, r)
    for mm_, zone in ((5, "waist_p50"), (20, "waist_p50")):
        r = mm.airgap(b, mc.landmarks(), b.v + mm_ / 1000 * b.n, shell(b, 0.80, 1.34), "top", 20_000)
        check(f"air gap: {mm_} mm shell", abs(r[zone] - mm_) < 0.06 * mm_ + 0.2, r[zone])


def poke(kind):
    """The inner layer is pushed through the outer one at known places of the properly nested smoke outfit."""
    b, L, N = mc.body(), smoke(kind), 100_000
    skin = mc.bvh(b.v, b.quads)

    def pushed(k, centre, radius, by):
        """Vertices within radius move away from the skin. Returns vertices and the moved triangles."""
        v, t = L[k]
        v2, near = v.copy(), np.flatnonzero(np.linalg.norm(v - centre, axis=1) < radius)
        for i in near:
            s = skin.find_nearest(Vector(v[i]))[0]
            d = v[i] - np.array(s)
            v2[i] += by * d / np.linalg.norm(d)
        m = np.zeros(len(v), bool)
        m[near] = True
        return v2, m[t].all(1), m[t].any(1)
    J = {n: np.array(p) for n, p in mc.landmarks()["joints"].items()}
    arm = J["left_arm"] + 0.45 * (J["left_elbow"] - J["left_arm"])
    tee, jac, tro = L["top"][0], L["jacket"][0], L["bottom"][0]
    at = lambda v, p: v[np.argmin(np.linalg.norm(v - p, axis=1))]
    top_of_sleeve, tee_hem_back = at(tee, arm + [0.03, 0, 0.08]), at(tee, [0.05, 0.3, 0.80])
    cases = [("sleeve through jacket", "top", "jacket", top_of_sleeve, 0.05), ("small sleeve spot through jacket", "top", "jacket", top_of_sleeve, 0.022),
             ("tee hem through jacket back", "top", "jacket", tee_hem_back, 0.05), ("trouser hip through tee", "bottom", "top", at(tro, [0.3, 0, 0.90]), 0.05)]
    for n, i, o in mc.pairs(L, "untucked"):
        r = mm.inter_layer(b, L[i], L[o], n=N)
        check(f"{kind} {n}: properly nested is 0 %, no triangle intersects", r["penetration_pct"] == 0 and r["intersecting_triangles"] == 0 and r["covered_samples"] > 5000, {k: r[k] for k in ("penetration_pct", "covered_samples")})
    for name, i, o, c, radius in cases:
        v2, inside, touched = pushed(i, c, radius, 0.055)
        r = mm.inter_layer(b, (v2, L[i][1]), L[o], n=N)
        area = np.linalg.norm(np.cross(v2[L[i][1][:, 1]] - v2[L[i][1][:, 0]], v2[L[i][1][:, 2]] - v2[L[i][1][:, 0]]), axis=1)
        want = 100 * area[inside].sum() / (area.sum() * r["covered_samples_raw"] / N)
        most = 100 * area[touched].sum() / (area.sum() * r["covered_samples_raw"] / N)
        check(f"{kind}: {name} exceeds {LIMIT} % and has the constructed size", LIMIT < r["penetration_pct"] and 0.75 * want <= r["penetration_pct"] <= 1.05 * most and r["intersecting_triangles"] > 0,
              {"measured": r["penetration_pct"], "constructed_between": [round(want, 3), round(most, 3)], "depth_mm": r["max_depth_mm"], "centre_error_mm": round(1000 * float(np.linalg.norm(np.array(r["penetrating_centre"]) - c)), 1)})
        if "sleeve through" in name:
            m = mm.inter_layer(b, (v2, L[i][1]), L[o], touched, n=N)
            check(f"{kind}: the same sleeve patch hidden by a mask is 0 %, raw still reports it", m["penetration_pct"] == 0 and m["intersecting_triangles"] == 0 and m["penetration_pct_raw_unmasked"] == r["penetration_pct"],
                  {"visible": m["penetration_pct"], "raw": m["penetration_pct_raw_unmasked"]})
            other = np.zeros(len(touched), bool)
            other[np.flatnonzero(~touched)[:200]] = True
            m = mm.inter_layer(b, (v2, L[i][1]), L[o], other, n=N)
            check(f"{kind}: a mask elsewhere does not hide it", m["penetration_pct"] > LIMIT, m["penetration_pct"])


def poke_web():
    poke("glb")


def poke_dense():
    poke("blend")


def armpit():
    """Side of the loose tee below the armpit: the nearest skin is the arm. Nested there is 0 %, cloth pushed out through the jacket there is found (Gate 3 files)."""
    g3 = "/home/higgs/multi-layer-bench/outputs/gate3/gate3_3layer_untucked"
    b = mc.body()
    (v, t), J = (mc.gc.garment_arrays(mc.open_layer(f"{g3}/case3a_{k}.glb"))[:2] for k in ("top", "jacket"))
    r = mm.inter_layer(b, (v, t), J, n=100_000)
    check("armpit: tee side inside the blazer is 0 %", r["penetration_pct"] == 0 and r["intersecting_triangles"] == 0, {k: r[k] for k in ("penetration_pct", "penetration_pct_without_torso_way", "covered_samples")})
    blazer = mc.bvh(*J)
    for sg in (1, -1):
        c = v[np.argmin(np.linalg.norm(v - [sg * 0.2, 0.072, 1.05], axis=1))]
        out = np.array(blazer.find_nearest(Vector(c))[0]) - c
        for past in (0.012, 0.025):
            v2 = v.copy()
            v2[np.linalg.norm(v - c, axis=1) < 0.025] += out * (1 + past / np.linalg.norm(out))
            r = mm.inter_layer(b, (v2, t), J, n=100_000)
            check(f"armpit: tee pushed {past * 1000:.0f} mm out through the blazer, {'left' if sg > 0 else 'right'}", r["penetration_pct"] > LIMIT and r["intersecting_triangles"] > 0, {k: r[k] for k in ("penetration_pct", "penetration_pct_without_torso_way", "intersecting_triangles")})


def poke_file():
    """Same idea through files: .blend with its stored face attribute, layer stage and pair stage as /verify runs them."""
    import bpy
    with tempfile.TemporaryDirectory() as d:
        for hidden in (True, False):
            ob = mc.open_layer(f"{SMOKE}/smoke_top.blend")[0]
            me, flag = ob.data, mc.polygon_flags(ob.data, ["occluded_by_jacket"])
            v, f = np.array([p.co for p in me.vertices]), np.array([p.vertices for p in me.polygons])
            c, want = v[f].mean(1), np.array([0.25, 0.02, 1.22]) if hidden else np.array([0.12, -0.1, 1.05])
            pool = np.flatnonzero(flag == hidden)
            from scipy.spatial import cKDTree
            depth = cKDTree(c[flag != hidden]).query(c[pool])[0]           # deep inside its own zone
            pool = pool[depth > 0.03]
            ctr = c[pool[np.argmin(np.linalg.norm(c[pool] - want, axis=1))]]
            near, b = np.linalg.norm(v - ctr, axis=1) < 0.015, mc.body()
            skin = mc.bvh(b.v, b.quads)
            for i in np.flatnonzero(near):
                u = Vector(v[i]) - skin.find_nearest(Vector(v[i]))[0]
                me.vertices[i].co = Vector(v[i]) + u.normalized() * 0.05
            bpy.ops.wm.save_as_mainfile(filepath=f"{d}/top.blend")
            job = lambda k, p: {"kind": "layer", "layer": k, "path": p, "npz": f"{d}/{k}.npz", "present": ["top", "jacket"], "occ": f"{SMOKE}/occlusion_masks.json"}
            mm.stage_layer(job("top", f"{d}/top.blend")), mm.stage_layer(job("jacket", f"{SMOKE}/smoke_jacket.blend"))
            r = mm.stage_pair({"inner": "top", "outer": "jacket", "inner_npz": f"{d}/top.npz", "outer_npz": f"{d}/jacket.npz", "rim_allowance": False})
            ok = r["penetration_pct_raw_unmasked"] > LIMIT and (r["penetration_pct"] == 0 if hidden else r["penetration_pct"] > LIMIT)
            check("file: poke in the stored occluded zone: visible 0 %, raw found" if hidden else "file: poke in the visible zone counts even with the mask active", ok, {"visible": r["penetration_pct"], "raw": r["penetration_pct_raw_unmasked"]})


def order():
    b = mc.body()
    at = lambda lo, hi, off: (b.v + off * b.n, shell(b, lo, hi))
    tucked_tee, tee_out, trousers = at(0.86, 1.30, 0.003), at(0.86, 1.30, 0.016), at(0.80, 1.04, 0.009)
    layer = lambda tee: {"top": tee, "bottom": trousers}

    def run(L, style):
        n, i, o = mc.pairs(L, style)[0]
        return mm.inter_layer(b, L[i], L[o], rim_allowance=style == "tucked_in", n=60_000)["penetration_pct"]
    r = {f"tee {'inside' if tee is tucked_tee else 'outside'}, judged as {s}": run(layer(tee), s) for tee in (tucked_tee, tee_out) for s in mc.STYLES}
    check("order: tee inside trousers is 0 % as tucked_in and wrong as untucked", r["tee inside, judged as tucked_in"] == 0 and r["tee inside, judged as untucked"] > 50, r)
    check("order: tee outside trousers is 0 % as untucked and wrong as tucked_in", r["tee outside, judged as untucked"] == 0 and r["tee outside, judged as tucked_in"] > 50, r)
    L = smoke("glb")
    r = {s: run(L, s) for s in mc.STYLES}
    check("order: the untucked smoke outfit judged as tucked_in fails", r["untucked"] == 0 and r["tucked_in"] > 50, r)
    names = {s: mc.pairs(mc.LAYERS, s) for s in mc.STYLES}
    check("order: only top_vs_bottom changes with the style, the jacket is always outside", names["untucked"][0] == ("top_vs_bottom", "bottom", "top") and names["tucked_in"][0] == ("top_vs_bottom", "top", "bottom")
          and names["untucked"][1:] == names["tucked_in"][1:] == [("top_vs_jacket", "top", "jacket"), ("bottom_vs_jacket", "bottom", "jacket")], names)


def rim():
    """A tucked tee whose blouse hangs over the outside of the waistband (rim at 1.04 m) without cutting through it."""
    b, hi, n = mc.body(), 1.04, len(mc.body().v)
    trousers = (b.v + 0.009 * b.n, shell(b, 0.80, hi))
    inside = shell(b, 0.86, 1.30)
    for hang, counted in ((0.025, False), (0.09, True)):
        v, t = np.concatenate([b.v + 0.003 * b.n, b.v + 0.020 * b.n]), np.concatenate([inside, shell(b, hi - hang, 1.10) + n])
        r = mm.inter_layer(b, (v, t), trousers, rim_allowance=True, n=60_000)
        ok = r["penetration_pct"] > LIMIT if counted else r["penetration_pct"] == 0 and r["over_waistband_rim_pct"] > 1
        check(f"rim: a blouse hanging {hang * 1000:.0f} mm over the waistband {'counts' if counted else 'is reported separately'}", ok, {k: r[k] for k in ("penetration_pct", "over_waistband_rim_pct", "penetration_pct_including_over_rim")})
    c = b.v[np.argmin(b.v[:, 1] + 10 * abs(b.v[:, 2] - 1.01) + 10 * abs(b.v[:, 0]))]
    off = np.where(np.linalg.norm(b.v - c, axis=1) < 0.025, 0.020, 0.003)[:, None]
    r = mm.inter_layer(b, (b.v + off * b.n, inside), trousers, rim_allowance=True, n=60_000)
    check("rim: cloth that cuts through just below the rim is not excused", r["penetration_pct"] > LIMIT and r["over_waistband_rim_pct"] == 0, {k: r[k] for k in ("penetration_pct", "over_waistband_rim_pct")})


def masks():
    import ml_occlusion as oc
    rng = np.random.default_rng(0)
    m = rng.random(1000) < 0.3
    check("mask: ranges round trip", (mc.expand(oc.to_ranges(m), 1000) == m).all() and oc.to_ranges(np.zeros(5, bool)) == [], len(oc.to_ranges(m)))
    b = mc.body()
    skin, t = mc.bvh(b.v, b.quads), shell(b, 0.80, 1.30)
    inner, outer = b.v + 0.006 * b.n, b.v + 0.012 * b.n
    r = {"covered": oc.hidden_triangles(inner, t[::7], mc.bvh(outer, shell(b, 0.70, 1.36)), skin).mean(), "nothing over it": oc.hidden_triangles(inner, t[::7], mc.bvh(outer + [0, 0, 9], t), skin).mean()}
    check("mask: cloth under a closed layer is mostly hidden, uncovered cloth never", r["covered"] > 0.5 and r["nothing over it"] == 0, r)
    occ = json.load(open(f"{SMOKE}/occlusion_masks.json"))
    uv = {k: gc.garment_arrays(mc.open_layer(f"{SMOKE}/smoke_{k}.glb"))[3] for k in ("top", "bottom")}
    get = lambda layer, present, f=None, o=occ: mc.web_mask(o, layer, present, f"{SMOKE}/smoke_{f or layer}.glb", uv[layer])
    n = {"jacket on": int(get("top", ["jacket", "bottom"]).sum()), "in file": sum(k for _, k in occ["layers"]["top"]["hidden_by"]["jacket"]["web_triangle_ranges"]), "jacket off": get("top", ["bottom"])}
    check("mask: applies only while the hiding layer is worn", n["jacket on"] == n["in file"] > 0 and n["jacket off"] is None, n)
    both, one = get("bottom", ["top", "jacket"]).sum(), get("bottom", ["top"]).sum()
    check("mask: two hiding layers are combined", both > one > 0, [int(one), int(both)])
    bad = json.loads(json.dumps(occ))
    bad["layers"]["top"]["web_probes"][3][1][0] += 0.05
    e = [raises(lambda: get("top", ["jacket"], o=bad)), raises(lambda: get("top", ["jacket"], f="jacket"))]
    check("mask: a mask of another file is refused", all(e), e)


def licence():
    policy = json.load(open(f"{ROOT}/specs/multi_layer/contract.json"))["license_policy"]
    with tempfile.TemporaryDirectory() as d:
        sp = f"{d}/envs/warp/lib/python3.12/site-packages"

        def dist(name, lic, env="warp"):
            p = f"{d}/envs/{env}/lib/python3.12/site-packages/{name}-1.0.dist-info"
            os.makedirs(p)
            open(f"{p}/METADATA", "w").write(f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\nLicense-Expression: {lic}\n\nbody\n")
            return p
        for p in ("numpy/linalg", "warp", "RobustSkinWeightsTransferCode", "trimesh/exchange", "PIL"):
            os.makedirs(f"{sp}/{p}")
        dist("numpy", "BSD-3-Clause"), dist("bpy", "GPL-3.0-or-later", "render")
        audit = lambda lic=(), mods=(): hy.license_audit(policy, lic, mods, d, tags=vm.license_tags)[0]
        clean = [audit(), audit([{"name": "rin-23/RobustSkinWeightsTransferCode", "license": "MIT"}], ["numpy", "warp.sim", "scipy.spatial", "trimesh.exchange.ply", "PIL.Image"])]
        check("licence: a clean tree passes, bpy only in the verification env", clean == [True, True], clean)
        import shutil
        tree, names = {}, {"cgal": "igl_copyleft_cgal.so", "libigl": "igl", "libigl (dist-info)": "libigl-2.6.dist-info", "nvdiffrast": "nvdiffrast", "cubvh": "cubvh", "sentfromspacevr": "sentfromspacevr", "robust-weight-transfer": "robust_weight_transfer",
                           "plyfile": "plyfile.py", "easydict": "easydict"}
        for k, x in names.items():
            os.makedirs(f"{sp}/{x}")
            tree[k] = audit()
            shutil.rmtree(f"{sp}/{x}")
        check("licence: every banned name is caught in an installed tree", not any(tree.values()), tree)
        mods = {x: audit((), ["numpy", x]) for x in ("CGAL.CGAL_Kernel", "igl.copyleft", "nvdiffrast.torch", "cubvh.api", "sentfromspacevr.rwt", "plyfile", "easydict")}
        check("licence: every banned name is caught as a loaded module", not any(mods.values()), mods)
        p = dist("somepackage", "GPL-3.0-or-later")
        gpl = audit()
        shutil.rmtree(p)
        os.makedirs(f"{d}/cache/hf/hub/models--briaai--RMBG-2.0")
        r = {"unlisted GPL package in a runtime env": gpl, "RMBG weights": audit(), "NC declaration": None}
        shutil.rmtree(f"{d}/cache")
        r["NC declaration"] = audit([{"name": "x", "license": "CC BY-NC-4.0"}])
        check("licence: GPL metadata, banned weights and NC declarations are caught", not any(r.values()), r)
        check("licence: the tree passes again after removal", audit(), True)


def hygiene():
    pats = json.load(open(f"{ROOT}/specs/multi_layer/contract.json"))["remote_isolation"]["foreign_ignored_patterns"]
    boot = open(f"{ROOT}/scripts/multi_layer/remote/bootstrap_ml_h200.sh").read()
    listed = eval(re.search(r"^FOREIGN = (\[.*\])$", boot, re.M).group(1))
    check("isolation: bootstrap and contract ignore the same patterns", listed == pats, len(pats))
    with tempfile.TemporaryDirectory() as d:
        for p in ("home/.cache", "home/multi-layer-bench/x", "home/garment-tee-bench", "home/hair-bench-v2", "home/turntable-vton-bench", "tmp"):
            os.makedirs(f"{d}/{p}")
        open(f"{d}/home/.bashrc", "w").close()
        empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        json.dump({"home_tree": [".cache", ".bashrc"], "sha256": {".bashrc": empty}, "own_files_in_tmp": [], "own_files_in_var_tmp": []}, open(f"{d}/b.json", "w"))
        iso = lambda: hy.isolation(pats, f"{d}/home", baseline=f"{d}/b.json", tmp_roots=(f"{d}/tmp",))[0]
        seq = {"clean": iso()}
        for f in ("home/garment-tee-bench/new", "home/hair-bench-v2/new", "home/turntable-vton-bench/new", "home/=4.49.0", "home/multi-layer-bench/y", "tmp/gpu_hair.lock", "tmp/gpu_tee.lock", "tmp/gpu_vton.lock", "tmp/gpu_multilayer.lock"):
            open(f"{d}/{f}", "w").close()
        os.makedirs(f"{d}/home/hair-bench-v9/z")
        seq["activity of all concurrent projects"] = iso()
        for f in ("home/stray.txt", "home/.cache/warp", "home/.condarc", "tmp/stray"):
            open(f"{d}/{f}", "w").close()
            seq[f"new {f}"] = iso()
            os.remove(f"{d}/{f}")
        open(f"{d}/home/.bashrc", "w").write("x")
        seq["edited .bashrc"] = iso()
        check("isolation: ignores the concurrent projects, finds every stray home, dotfile or temp write", list(seq.values()) == [True, True] + [False] * 5, seq)
        check("isolation: a missing baseline is not clean", not hy.isolation(pats, f"{d}/home", baseline=f"{d}/none.json", tmp_roots=())[0], False)
        n0 = vm.temp_residuals(f"{d}/tmp/none")[0]
        os.makedirs(f"{d}/inputs/a")
        open(f"{d}/inputs/a/photo.png", "w").close()
        check("temp input residuals are counted", (n0, vm.temp_residuals(f"{d}/inputs")[0]) == (0, 1), [n0, 1])
    import vram_monitor_ml as vr
    R, H = vr.ROOT, "/home/higgs/garment-tee-bench"
    got = [vr.belongs(R + "/repo", "/usr/bin/python3", []), vr.belongs("/", R + "/envs/warp/bin/python", []), vr.belongs("/", "/usr/bin/python3", ["python3", R + "/x.py"]),
           vr.belongs(H, H + "/envs/a/bin/python", ["python"]), vr.belongs(H, H + "/envs/a/bin/python", ["python", R + "/x"]), vr.belongs(R + "-old", "/usr/bin/python3", [])]
    check("VRAM: own and foreign processes are told apart", got == [True, True, True, False, False, False], got)
    envs = {"real home": {"HOME": "/home/higgs"}, "other project": {**os.environ, "X": "/home/higgs/garment-tee-bench/cache"}, "ours": dict(os.environ)}
    code = {k: subprocess.run([sys.executable, "-c", "import ml_guard"], cwd=f"{ROOT}/scripts/multi_layer/remote", env=e, capture_output=True).returncode for k, e in envs.items()}
    check("guard: scripts stop when HOME or a variable points outside the workspace", code["real home"] == 1 and code["other project"] == 1 and code["ours"] == 0, code)


def files():
    import bpy
    with tempfile.TemporaryDirectory() as d:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add()
        bpy.ops.object.armature_add()
        ob, arm = bpy.data.objects["Sphere"], bpy.data.objects["Armature"]
        ob.parent = arm
        ob.modifiers.new("a", "ARMATURE").object = arm
        ob.vertex_groups.new(name="Bone").add(range(len(ob.data.vertices)), 1.0, "REPLACE")
        pose = arm.pose.bones[0]
        for frame, z in ((0, 0.0), (10, 5.0)):                                # moves away after frame 0
            pose.location = (0, z, 0)
            pose.keyframe_insert("location", frame=frame)
        bpy.ops.export_scene.gltf(filepath=f"{d}/plain.glb")
        subprocess.run([f"{mc.GB}/tools/bin/draco-glb", "encode", f"{d}/plain.glb", f"{d}/draco.glb"], check=True, stdout=subprocess.DEVNULL)
        check("Draco flag: plain and compressed files are told apart", (mc.is_draco(f"{d}/plain.glb"), mc.is_draco(f"{d}/draco.glb")) == (False, True), [False, True])
        n = {}
        for k in ("plain", "draco"):
            obs = mc.open_layer(f"{d}/{k}.glb")
            v, t, _, _ = gc.garment_arrays(obs)
            n[k] = [len(obs), len(t), len([o for o in bpy.data.objects if o.type == "MESH"]) - len(obs), bpy.context.scene.frame_current, round(float(np.abs(v).max()), 2)]
        check("skinned GLB: helper mesh excluded, measured at frame 0, Draco reads the same", n["plain"] == n["draco"] and n["plain"][0] == 1 and n["plain"][2] >= 1 and n["plain"][3:] == [0, 1.0], n)
    w = {k: mm.web_info(f"{SMOKE}/smoke_{k}.glb") for k in mc.LAYERS}
    r = {k: [x["sheen_weight"], x["base_color_px"], x["draco_compressed"], x["triangles"] == len(mc.glb_triangles(f"{SMOKE}/smoke_{k}.glb")[0])] for k, x in w.items()}
    check("web file: sheen weight survives the export, 2K base colour, Draco, triangle count", r == {"top": [0.32, 2048, True, True], "bottom": [0.28, 2048, True, True], "jacket": [0.34, 2048, True, True]}, r)


def pictures():
    import bpy
    img, ids = np.full((200, 200, 3), 190), np.zeros((200, 200, 3), int)
    ids[50:150, 50:150] = [255, 0, 0]                # 10,000 tee pixels
    ids[150:, :] = [0, 0, 255]                       # jacket below
    img[50:53, 50:150], img[150:, :], img[:20] = 252, 255, 255
    r = {k: mm.image_exposure(img, mm.layer_pixels(ids, k))["clipped_white_pct"] for k in mc.LAYERS}
    check("blowout: 300 of 10,000 tee pixels is 3 %, jacket and background do not count", r == {"top": 3.0, "bottom": None, "jacket": 100.0}, r)
    b = mc.body()
    t = shell(b, 0.80, 1.30)
    for value in (0.86, 0.95):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        vm.image_pixels.__defaults__[0].clear()
        im = bpy.data.images.new("white", 64, 64)
        im.pixels.foreach_set(np.tile(np.array([value, value, value, 1], np.float32), 64 * 64))
        m = bpy.data.materials.new("cloth")
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.image = im
        m.node_tree.links.new(n.outputs[0], mc.principled("cloth").inputs["Base Color"])
        r = mm.colour(np.array(["cloth"] * len(t)), b.v, t, np.random.default_rng(0).random((len(t), 3, 2)))["albedo_srgb_max"]
        check(f"albedo: texture of sRGB {value} is measured as {value}", abs(r - value) < 0.004, r)


def main():
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    if arg("--group"):
        globals()[arg("--group")]()
        with open(arg("--out-json"), "w") as f:
            json.dump(results, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        return
    merged, broken = {}, []
    with tempfile.TemporaryDirectory() as d:
        jobs = {g: subprocess.Popen([sys.executable, os.path.abspath(__file__), "--group", g, "--out-json", f"{d}/{g}.json"], stdout=open(f"{d}/{g}.log", "w"), stderr=subprocess.STDOUT) for g in GROUPS}
        for g, p in jobs.items():
            if p.wait() or not os.path.isfile(f"{d}/{g}.json"):
                broken.append(g)
                print(f"group {g} crashed:\n{open(f'{d}/{g}.log').read()[-1500:]}")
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
        sys.path.insert(0, os.path.join(ROOT, "scripts", "multi_layer", "remote"))
        import ml_common as mc  # noqa: E402  (first: guard, then bpy)
        import ml_hygiene as hy  # noqa: E402
        import numpy as np  # noqa: E402
        import verify_ml_metrics as mm  # noqa: E402
        from mathutils import Vector  # noqa: E402
        from ml_common import gc, vm  # noqa: E402
    main()
