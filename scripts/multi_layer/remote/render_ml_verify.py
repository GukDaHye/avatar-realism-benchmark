#!/usr/bin/env python3
"""Seven fixed Cycles views of one to three worn layers, layer id pictures, and the combined contact sheet.

  render_ml_verify.py --layer top=t.blend [--layer bottom=b.blend] [--layer jacket=j.blend] --hdri studio.exr --out-dir <dir>
      [--occlusion-json m.json] [--extra-metrics x.json] [--only front,back]
  render_ml_verify.py --sheet-only --out-dir <dir>      rebuild contact_sheet.png from metrics.json, renders/ and web_renders/

Azimuth: 0 = front, + = camera toward subject-left (+X). Cameras are fixed to the mannequin; only the lettering close-up follows
the garment (centre of the dark ink on the tee front). Triangles hidden by the occlusion mask are not rendered, as in the browser.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_common as mc  # noqa: E402  (first: guard, then bpy)
import bpy  # noqa: E402
import numpy as np  # noqa: E402
import render_garment_verify as rg  # noqa: E402
import render_verify_bpy as rv  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from ml_common import gc, vm  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FOV, BG_SRGB = 40.0, 153  # #999999 = sRGB 0.60
FULL = dict(target=(0, 0, 0.80), span=1.88, size=(1620, 2160), el=0)
CLOSE = dict(size=(2048, 2048))
VIEWS = {"front": dict(FULL, az=0), "left45": dict(FULL, az=-45), "right45": dict(FULL, az=45), "back": dict(FULL, az=180),
         "waistline_closeup": dict(CLOSE, target=(0.02, -0.03, 0.96), span=0.62, az=22, el=4),
         # From below: shows cuffs and armpit, where three sleeves nest and the air gap opens.
         "armpit_sleeve_overlap_closeup": dict(CLOSE, target=(0.24, 0.0, 1.14), span=0.62, az=32, el=-26),
         "open_jacket_lettering_closeup": dict(CLOSE, target=None, span=0.46, az=0, el=0)}
WEB_VIEWS = ["r3f_front", "r3f_left45", "r3f_back", "r3f_waistline"]
ID_COLOUR = {"top": (1, 0, 0), "bottom": (0, 1, 0), "jacket": (0, 0, 1), None: (0, 0, 0)}


def camera_matrix(target, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    return Matrix.Translation(Vector(target) + d * dist) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()


def lettering_target(obs):
    """Centre of the ink on the front of the tee, whether or not a jacket covers part of it; chest centre when there is none."""
    if obs:
        b = mc.body()
        v, t, mats, uvs = gc.garment_arrays(obs)
        p, uv, k = vm.surface_samples(v, t, uvs, 60_000)
        lab = mc.base_color(mats, k, uv)[1]
        if lab is not None:
            ink = lab[:, 0] < 60
            ink[ink] = mc.visible_from((0, -1, 0), v, t, p[ink], k[ink], [mc.bvh(b.v, b.quads)])
            if ink.sum() > 30:
                q = p[ink]
                return [float(x) for x in (np.quantile(q, 0.05, 0) + np.quantile(q, 0.95, 0)) / 2], "ink_centre"
    return [0.0, -0.12, 1.12], "chest_default"


def flat_material(name, rgb):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    e.inputs["Color"].default_value = (*rgb, 1)
    nt.links.new(e.outputs[0], o.inputs[0])
    return m


def hide_masked(obs, names):
    """Give masked faces a transparent material. Returns how many base-mesh faces are hidden."""
    if not names:
        return 0
    m, n = bpy.data.materials.new("occlusion_masked"), 0
    m.node_tree.nodes.clear()
    o, t = m.node_tree.nodes.new("ShaderNodeOutputMaterial"), m.node_tree.nodes.new("ShaderNodeBsdfTransparent")
    m.node_tree.links.new(t.outputs[0], o.inputs[0])
    for ob in obs:
        f = mc.polygon_flags(ob.data, names)
        if f.any():
            ob.data.materials.append(m)
            idx = np.empty(len(f), np.int32)
            ob.data.polygons.foreach_get("material_index", idx)
            idx[f] = len(ob.data.materials) - 1
            ob.data.polygons.foreach_set("material_index", idx)
            ob.data.update()
            n += int(f.sum())
    return n


def render(a):
    t0 = time.time()
    out, ids = os.path.join(a.out_dir, "renders"), os.path.join(a.out_dir, "ids")
    os.makedirs(out, exist_ok=True), os.makedirs(ids, exist_ok=True)
    load = lambda p: json.load(open(p)) if p else {}
    extra, occ = load(a.extra_metrics), load(a.occlusion_json)
    files = dict(x.split("=", 1) for x in a.layer)
    names = [n for n in VIEWS if not a.only or n in a.only.split(",")]
    vm.image_pixels.__defaults__[0].clear()
    bpy.ops.wm.open_mainfile(filepath=mc.BODY_BLEND, load_ui=False, use_scripts=False)
    scene, info = rg.setup(a.samples)
    layer = {k: rg.append_garment(p) for k, p in files.items()}
    scene.frame_set(0)
    bpy.context.view_layer.update()
    target, how = (extra["lettering_xyz"], "extra_metrics") if extra.get("lettering_xyz") else lettering_target(layer.get("top"))
    hidden = {k: hide_masked(obs, [r["blend_face_attribute"] for o, r in (occ.get("layers", {}).get(k, {}).get("hidden_by") or {}).items() if o in files and o != k]) for k, obs in layer.items()}
    rv.BG_SRGB = BG_SRGB
    bg, grey18 = rv.background_level(scene, out)
    rv.make_world(scene, a.hdri, bg)
    cam = bpy.data.objects.new("verify_cam", bpy.data.cameras.new("verify_cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit, cam.data.angle, cam.data.clip_start = "AUTO", math.radians(FOV), 0.005

    def shoot(n, folder, samples):
        s = VIEWS[n]
        d = s["span"] / 2 / math.tan(math.radians(FOV) / 2)
        cam.matrix_world = camera_matrix(s["target"] or target, s["az"], s["el"], d)
        scene.render.resolution_x, scene.render.resolution_y = s["size"]
        scene.cycles.samples = samples
        scene.render.filepath = os.path.join(folder, n + ".png")
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        return round(d, 3), round(time.time() - ts, 2)

    shots = []
    for n in names:
        d, sec = shoot(n, out, a.samples)
        s = VIEWS[n]
        shots.append({"view": n, "file": f"renders/{n}.png", "azimuth_deg": s["az"], "elevation_deg": s["el"], "size_px": list(s["size"]), "span_m": s["span"],
                      "samples": scene.cycles.samples, "camera_distance_m": d, "render_sec": sec})
        print(f"[render] {n} {sec}s", flush=True)
    # Layer id pictures from the same cameras: top red, bottom green, jacket blue, everything else black.
    flat = {k: flat_material(f"id_{k}", c) for k, c in ID_COLOUR.items()}
    owner = {o: k for k, obs in layer.items() for o in obs}
    for o in scene.objects:
        if o.type in ("MESH", "CURVES", "CURVE"):
            if not o.material_slots:
                o.data.materials.append(flat[owner.get(o)])
            for s in o.material_slots:
                if not (s.material and s.material.name.startswith("occlusion_masked")):
                    s.material = flat[owner.get(o)]
    scene.world = None
    rv.set_enum(scene.view_settings, "view_transform", ["Raw", "Standard"])
    scene.view_settings.exposure = 0
    for n in names:
        shoot(n, ids, 4)
    info.update(blender_version=bpy.app.version_string, exposure_ev=rv.EXPOSURE_EV, fov_deg=FOV, background_srgb="#999999", background_scene_linear=round(bg, 5),
                scene_grey18_displays_as_srgb=grey18, denoise=False, lettering_target={"xyz": [round(x, 4) for x in target], "source": how},
                masked_faces_not_rendered=hidden, renders=shots, render_total_sec=round(time.time() - t0, 1), loaded_modules=sorted(sys.modules))
    with open(os.path.join(a.out_dir, "render_info.json"), "w") as f:
        json.dump(info, f, indent=2)


def font(size, bold=False):
    p = f"{mc.GB}/envs/render/fonts/{'Ubuntu-B' if bold else 'DejaVuSans'}.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default(size)


def contact_sheet(out):
    m = json.load(open(os.path.join(out, "metrics.json")))
    rd, web, L = m["render"], m["webgl2"], m["layers"]
    f = lambda x, u="", p="": "n/a" if x is None else f"{x:{p}}{u}"
    per = lambda fn: "   ".join(f"{k} {fn(x)}" for k, x in L.items())
    ip = m["inter_layer_penetration_pct"]
    lines = [f"{m['garment_name']}    {m['track']}    {m['style']}    layers {' + '.join(L)}    {m['created_at']}",
             "body penetration dense/web %:  " + per(lambda x: f"{f(x['body_penetration_pct_dense'], '', '.3f')} / {f(x['body_penetration_pct_web'], '', '.3f')}")
             + "      layer pairs dense/web % (raw without mask):  " + "   ".join(f"{n} {x['dense']['penetration_pct']:.3f} / {x['web']['penetration_pct']:.3f} ({x['worst_pct_raw_unmasked']:.3f})" for n, x in ip["pairs"].items()),
             f"tee albedo max sRGB {f(m['albedo_white_srgb_max'])}    clipped white Cycles {f(m['rendered_clipped_white_pct'], ' %')} / WebGL2 {f(m['web_clipped_white_pct'], ' %')}    roughness  " + per(lambda x: f(x["roughness_median"]))
             + "    sheen blend/web  " + per(lambda x: f"{f(x['sheen_weight'])}/{f(x['sheen_weight_web'])}"),
             "web GLB  " + per(lambda x: f"{x['glb_size_mb']} MB, {x['web_poly_count']:,} tris, Draco {'yes' if x['draco_compressed'] else 'NO'}") + f"    R3F {f(web['r3f_ms_per_frame'])} ms/frame (median of {len(web['runs_ms_per_frame'])})  {web['draw_calls']} draw calls"
             + f"    toggle {f(web['layer_toggle_ms'])} ms  swap {f(web['layer_swap_ms'])} ms",
             f"VRAM own {f(m['peak_vram_own_gb'], ' GB')} / GPU {f(m['peak_vram_gpu_gb'], ' GB')} ({m['peak_vram_source']})  residual own {f(m['residual_vram_own_mib'], ' MiB')}    temp inputs {m['temp_input_residuals']}    "
             f"isolation {'clean' if m['isolation_clean'] else 'NOT CLEAN'}    licence audit {'no findings' if m['license_audit_pass'] else 'FINDINGS'}    occlusion mask {'active' if m['occlusion_mask_active'] else 'none'}",
             f"Cycles: {rd['view_transform']} {rd['exposure_ev']:+.2f} EV, FOV {rd['fov_deg']:.0f}°, {rd['cycles_backend']} {rd['gpu'][0]}, no denoise    |    WebGL2: three r{web['three_revision']} + R3F, {web['tone_mapping']} exposure {web['exposure']}, {web['renderer']}"]
    W, H, PAD, LABEL, COLS = 750, 1000, 12, 36, 4
    shots = [(os.path.join(out, "renders", n + ".png"), f"Cycles  {n}  ({s['az']:+d}°)") for n, s in VIEWS.items()]
    shots += [(os.path.join(out, "web_renders", n + ".png"), f"WebGL2 R3F  {n}") for n in WEB_VIEWS]
    head = 28 + 42 * len(lines)
    sheet = Image.new("RGB", (PAD + COLS * (W + PAD), head + 3 * (H + LABEL + PAD)), (28, 28, 28))
    d = ImageDraw.Draw(sheet)
    for i, line in enumerate(lines):
        size = 30 if i == 0 else 24
        while d.textlength(line, font=font(size, i == 0)) > sheet.width - 3 * PAD:
            size -= 1
        d.text((PAD + 4, 14 + 42 * i), line, font=font(size, i == 0), fill=(240, 240, 240))
    for i, (path, label) in enumerate(shots):
        x, y = PAD + i % COLS * (W + PAD), head + i // COLS * (H + LABEL + PAD)
        d.text((x + 4, y + 5), label, font=font(20), fill=(225, 225, 225))
        if not os.path.isfile(path):
            d.text((x + 4, y + LABEL + 20), "not rendered", font=font(20), fill=(220, 120, 120))
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((W, H), Image.LANCZOS)
            sheet.paste(im, (x + (W - im.width) // 2, y + LABEL + (H - im.height) // 2))
    sheet.save(os.path.join(out, "contact_sheet.png"), optimize=True)
    print(f"[contact_sheet] {sheet.width}x{sheet.height}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", action="append", default=[], help="name=file.blend")
    ap.add_argument("--hdri")
    ap.add_argument("--occlusion-json")
    ap.add_argument("--extra-metrics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--only", help="comma-separated views (quick look)")
    ap.add_argument("--sheet-only", action="store_true")
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    if a.sheet_only:
        return contact_sheet(a.out_dir)
    if not (a.layer and a.hdri):
        ap.error("--layer and --hdri are required")
    render(a)


if __name__ == "__main__":
    main()
