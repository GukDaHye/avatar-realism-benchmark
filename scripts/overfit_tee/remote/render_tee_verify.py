#!/usr/bin/env python3
"""Six fixed Cycles views of a tee on the canonical mannequin, garment masks, and the combined contact sheet.

  render_tee_verify.py --garment tee.blend --hdri tee_studio.exr --out-dir <dir> [--extra-metrics x.json] [--only front,back]
  render_tee_verify.py --sheet-only --out-dir <dir>      rebuild contact_sheet.png from metrics.json, renders/ and web_renders/

Azimuth: 0 = front, + = camera toward subject-left (+X). Cameras are fixed to the mannequin; only the lettering close-up
follows the garment (centre of the dark ink on the front). Run GPU renders under gpu_lock_h200.sh.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tee_common as tc  # noqa: E402
from tee_common import gc, vm  # noqa: E402
import render_garment_verify as rg  # noqa: E402
import render_verify_bpy as rv  # noqa: E402

FOV, BG_SRGB = 40.0, 153  # #999999 = sRGB 0.60
UPPER = dict(target=(0, -0.01, 1.13), span=1.26, size=(1728, 2160), el=0)
VIEWS = {"front": dict(UPPER, az=0), "left45": dict(UPPER, az=-45), "right45": dict(UPPER, az=45), "back": dict(UPPER, az=180),
         "lettering_closeup": dict(target=None, span=0.42, size=(2048, 2048), az=0, el=0),
         # From below at the side: shows the inside of the hem and cuff, so the gap between cloth and body is visible.
         "waist_armpit_airgap_closeup": dict(target=(0.10, 0.0, 1.03), span=0.72, size=(2048, 2048), az=40, el=-24)}
WEB_VIEWS = ["r3f_front", "r3f_left45", "r3f_back"]


def camera_matrix(target, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    return Matrix.Translation(Vector(target) + d * dist) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()


def lettering_target(obs):
    """Centre of the ink seen from the front; chest centre when there is none."""
    b = tc.body()
    v, t, mats, uvs = gc.garment_arrays(obs)
    p, uv, k = vm.surface_samples(v, t, uvs, 60_000)
    lab = tc.base_color(mats, k, uv)[1]
    if lab is not None:
        ink = lab[:, 0] < 60
        ink[ink] = tc.visible_from((0, -1, 0), v, t, p[ink], k[ink], tc.bvh(b.v, b.quads))
        if ink.sum() > 30:
            q = p[ink]
            return [float(x) for x in (np.quantile(q, 0.05, 0) + np.quantile(q, 0.95, 0)) / 2], "ink_centre"
    front = p[(abs(p[:, 0]) < 0.03) & (abs(p[:, 2] - 1.12) < 0.03)]
    return [0.0, float(front[:, 1].min()) if len(front) else -0.12, 1.12], "chest_default"


def flat_material(name, value):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    e.inputs["Color"].default_value = (value, value, value, 1)
    nt.links.new(e.outputs[0], o.inputs[0])
    return m


def render(a):
    t0 = time.time()
    out, masks = os.path.join(a.out_dir, "renders"), os.path.join(a.out_dir, "masks")
    os.makedirs(out, exist_ok=True), os.makedirs(masks, exist_ok=True)
    extra = json.load(open(a.extra_metrics)) if a.extra_metrics else {}
    names = [n for n in VIEWS if not a.only or n in a.only.split(",")]
    vm.image_pixels.__defaults__[0].clear()
    bpy.ops.wm.open_mainfile(filepath=tc.BODY_BLEND, load_ui=False, use_scripts=False)
    scene, info = rg.setup(a.samples)
    obs = rg.append_garment(a.garment)
    bpy.context.view_layer.update()
    target, how = (extra["lettering_xyz"], "extra_metrics") if extra.get("lettering_xyz") else lettering_target(obs)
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
        d, sec = shoot(n, out, a.samples * (2 if n.endswith("closeup") else 1))
        s = VIEWS[n]
        shots.append({"view": n, "file": f"renders/{n}.png", "azimuth_deg": s["az"], "elevation_deg": s["el"], "size_px": list(s["size"]), "span_m": s["span"],
                      "samples": scene.cycles.samples, "camera_distance_m": d, "render_sec": sec})
        print(f"[render] {n} {sec}s", flush=True)
    # Garment masks: same cameras, flat white garment on black.
    white, black = flat_material("mask_white", 1.0), flat_material("mask_black", 0.0)
    for o in scene.objects:
        if o.type in ("MESH", "CURVES", "CURVE"):
            m = white if o in obs else black
            if not o.material_slots:
                o.data.materials.append(m)
            for s in o.material_slots:
                s.material = m
    scene.world = None
    rv.set_enum(scene.view_settings, "view_transform", ["Raw", "Standard"])
    scene.view_settings.exposure = 0
    for n in names:
        shoot(n, masks, 4)
    info.update(blender_version=bpy.app.version_string, exposure_ev=rv.EXPOSURE_EV, fov_deg=FOV, background_srgb="#999999", background_scene_linear=round(bg, 5),
                scene_grey18_displays_as_srgb=grey18, denoise=False, lettering_target={"xyz": [round(x, 4) for x in target], "source": how},
                renders=shots, render_total_sec=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "render_info.json"), "w") as f:
        json.dump(info, f, indent=2)


def font(size, bold=False):
    p = f"{tc.GB}/envs/render/fonts/{'Ubuntu-B' if bold else 'DejaVuSans'}.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default(size)


def contact_sheet(out):
    m = json.load(open(os.path.join(out, "metrics.json")))
    rd, web, g = m["render"], m.get("webgl2") or {}, m["airgap_ease_mm"]
    f = lambda x, u="", p="": "n/a" if x is None else f"{x:{p}}{u}"
    lines = [f"{m['garment_name']}    {m['track']}    mode {m['mode']}    {m['created_at']}",
             f"clipping dense {f(m['clipping_pct_dense'], ' %', '.3f')} / web {f(m['clipping_pct_web'], ' %', '.3f')}    air gap mm (p50) chest {f(g['chest_p50'])}  waist {f(g['waist_p50'])}  "
             f"back {f(g['back_p50'])}  cuff {f(g['sleeve_cuff_p50'])}  min {f(g['min_clearance_mm'])}    side seam ΔE {f(m['side_seam_delta_e'])}    back ink {f(m['mode1_back_dark_ink_bleed_pct'], ' %')}",
             f"albedo max sRGB {f(m['albedo_white_srgb_max'])}    clipped white Cycles {f(m['rendered_clipped_white_pct'], ' %')} / WebGL2 {f(m['web_clipped_white_pct'], ' %')}    "
             f"roughness {f(m['roughness_median'])}    sheen {f(m['sheen_weight'])}    metallic {f(m['metallic_max'])}    isolation {'clean' if m['isolation_clean'] else 'NOT CLEAN'}    "
             f"temp inputs {m['temp_input_residuals']}    licence audit {'no findings' if m['license_audit_pass'] else 'FINDINGS'}",
             f"web GLB {f(m['glb_size_mb'], ' MB')}  {f(m['web_poly_count'], p=',')} tris  Draco {'yes' if m['draco_compressed'] else 'NO'}  textures {m['embedded_tex_max_px']} px    "
             f"R3F {f(m['r3f_ms_per_frame'], ' ms/frame')}  {f(m['r3f_draw_calls'])} draw calls    VRAM own {f(m['peak_vram_own_gb'], ' GB')} / GPU {f(m['peak_vram_gpu_gb'], ' GB')} ({m['peak_vram_source']})",
             f"Cycles: {rd['view_transform']} {rd['exposure_ev']:+.2f} EV, FOV {rd['fov_deg']:.0f}°, {rd['cycles_backend']} {rd['gpu'][0]}, no denoise    |    "
             f"WebGL2: three r{web.get('three_revision')} + R3F, {web.get('tone_mapping')} exposure {web.get('exposure')}, {web.get('renderer', 'not captured')}"]
    W, H, PAD, LABEL, COLS = 800, 1000, 12, 36, 3
    shots = [(n, os.path.join(out, "renders", n + ".png"), f"Cycles  {n}  ({VIEWS[n]['az']:+d}°)") for n in VIEWS]
    shots += [(n, os.path.join(out, "web_renders", n + ".png"), f"WebGL2 R3F  {n}") for n in WEB_VIEWS]
    head = 28 + 42 * len(lines)
    sheet = Image.new("RGB", (PAD + COLS * (W + PAD), head + 3 * (H + LABEL + PAD)), (28, 28, 28))
    d = ImageDraw.Draw(sheet)
    for i, line in enumerate(lines):
        size = 30 if i == 0 else 24
        while d.textlength(line, font=font(size, i == 0)) > sheet.width - 3 * PAD:
            size -= 1
        d.text((PAD + 4, 14 + 42 * i), line, font=font(size, i == 0), fill=(240, 240, 240))
    for i, (n, path, label) in enumerate(shots):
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
    ap.add_argument("--garment")
    ap.add_argument("--hdri")
    ap.add_argument("--extra-metrics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=256, help="body views; close-ups use twice as many")
    ap.add_argument("--only", help="comma-separated views (quick look)")
    ap.add_argument("--sheet-only", action="store_true")
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    if a.sheet_only:
        return contact_sheet(a.out_dir)
    if not (a.garment and a.hdri):
        ap.error("--garment and --hdri are required")
    render(a)


if __name__ == "__main__":
    main()
