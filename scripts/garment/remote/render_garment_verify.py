#!/usr/bin/env python3
"""Fixed-camera garment renders on both mannequins (headless Cycles CUDA/OPTIX) and the labelled contact sheet.

  render_garment_verify.py --garment fitted.blend --slot top --hdri neutral_studio.exr --out-dir <dir> [--extra-metrics j]
  render_garment_verify.py --sheet-only --out-dir <dir>      rebuild contact_sheet.png from metrics.json and renders/

Azimuth: 0 = front, + = camera toward subject-left (+X), 180 = back. The camera is fixed to the mannequin, not to the
garment, so every candidate is framed identically. Run GPU renders under gpu_lock_h200.sh.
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
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "remote")]
import garment_common as gc  # noqa: E402
from render_verify_bpy import EXPOSURE_EV, FOV, VIEW_PREFERENCE, available_transforms, background_level, make_world, set_enum  # noqa: E402

FULL_SIZE, CLOSE_SIZE, FULL_SPAN = (1620, 2160), (2048, 2048), 1.80
VIEWS = [("full_front", "base", 0), ("full_left45", "base", -45), ("full_right45", "base", 45), ("full_side", "base", 90),
         ("full_back", "base", 180), ("fabric_closeup", "base", -20),
         ("max_body_front", gc.MAX_KEY, 0), ("max_body_side", gc.MAX_KEY, 90)]
CLOSEUP = {"top": (0.045, 1.285), "outer": (0.045, 1.255), "skirt": (0.06, 0.965), "bottom": (0.06, 0.965)}  # x, z
CLOSEUP_SPAN = 0.26


def setup(samples):
    scene = bpy.context.scene
    for o in [o for o in scene.objects if o.type in ("LIGHT", "CAMERA", "LIGHT_PROBE")]:
        bpy.data.objects.remove(o)
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend = None
    for b in ("OPTIX", "CUDA"):
        prefs.compute_device_type = b
        prefs.get_devices()
        gpus = [d.name for d in prefs.devices if d.type == b]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == b
            backend = b
            break
    if not backend:
        raise SystemExit("no OPTIX/CUDA device: refusing to fall back to CPU")
    c, r, vs = scene.cycles, scene.render, scene.view_settings
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "GPU", samples, True, 0.01
    c.use_denoising, c.seed, c.max_bounces, c.transparent_max_bounces = False, 0, 12, 32
    r.film_transparent, r.use_border, r.use_compositing, r.use_sequencer = False, False, False, False
    r.resolution_percentage, r.pixel_aspect_x, r.pixel_aspect_y, r.dither_intensity = 100, 1, 1, 0
    r.use_persistent_data = True
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "8"
    scene.display_settings.display_device = "sRGB"
    options = available_transforms(vs)
    chosen = set_enum(vs, "view_transform", VIEW_PREFERENCE)
    vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping = "None", EXPOSURE_EV, 1.0, False
    return scene, {"cycles_backend": backend, "gpu": gpus, "view_transform": chosen, "view_transforms_available": options}


def append_garment(path):
    if path.lower().endswith(".blend"):
        with bpy.data.libraries.load(os.path.abspath(path), link=False) as (src, dst):
            dst.objects = list(src.objects)
        new = [o for o in dst.objects if o]
        obs = [o for o in new if o.type == "MESH" and not o.hide_render and len(o.data.polygons) and not gc.is_body(o)]
        for o in obs:
            bpy.context.scene.collection.objects.link(o)
    else:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
        obs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not obs:
        raise SystemExit("no garment mesh to render")
    return obs


def hide_masked(body, mask):
    """Remove body faces whose corners are all masked, as the runtime body mask would."""
    if not mask:
        return 0
    m = np.zeros(len(body.data.vertices), bool)
    m[np.asarray(mask, int)] = True
    mat = bpy.data.materials.new("body_masked")
    mat.node_tree.nodes.clear()
    out, tr = mat.node_tree.nodes.new("ShaderNodeOutputMaterial"), mat.node_tree.nodes.new("ShaderNodeBsdfTransparent")
    mat.node_tree.links.new(tr.outputs[0], out.inputs[0])
    body.data.materials.append(mat)
    slot, n = len(body.data.materials) - 1, 0
    for p in body.data.polygons:
        if m[list(p.vertices)].all():
            p.material_index = slot
            n += 1
    return n


def camera_matrix(target, az, dist):
    a = math.radians(az)
    out = Vector((math.sin(a), -math.cos(a), 0))
    return Matrix.Translation(Vector(target) + out * dist) @ out.to_track_quat("Z", "Y").to_matrix().to_4x4()


def render(a):
    t0 = time.time()
    renders = os.path.join(a.out_dir, "renders")
    os.makedirs(renders, exist_ok=True)
    extra = json.load(open(a.extra_metrics)) if a.extra_metrics else {}
    mask = (extra.get("body_mask") or {}).get("vertex_indices") or []
    only = set(a.only.split(",")) if a.only else None
    dist = FULL_SPAN / 2 / math.tan(math.radians(FOV) / 2)
    shots, info = [], {}
    for preset, name in (("base", "gnm_mannequin_base"), (gc.MAX_KEY, "gnm_mannequin_max")):
        views = [v for v in VIEWS if v[1] == preset and (not only or v[0] in only)]
        if not views:
            continue
        bpy.ops.wm.open_mainfile(filepath=f"{a.mannequin_dir}/{name}.blend", load_ui=False, use_scripts=False)
        body = bpy.data.objects["gnm_mannequin"]
        scene, info = setup(a.samples)
        obs = append_garment(a.garment)
        morph = gc.set_preset(obs, preset)
        hidden = hide_masked(body, mask)
        bg, grey18 = background_level(scene, renders)
        make_world(scene, a.hdri, bg)
        cam = bpy.data.objects.new("verify_cam", bpy.data.cameras.new("verify_cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
        cam.data.sensor_fit, cam.data.angle, cam.data.clip_start = "AUTO", math.radians(FOV), 0.005
        for view, _, az in views:
            if view == "fabric_closeup":
                x, z = extra.get("closeup_xz") or CLOSEUP[a.slot]
                gv, gt, *_ = gc.garment_arrays(obs)
                tree = BVHTree.FromPolygons(gv.astype(float).tolist(), gt.tolist())
                hit = tree.ray_cast(Vector((x, -2, z)), Vector((0, 1, 0)))[0]
                if hit is None:
                    raise SystemExit(f"no garment at close-up target x={x} z={z}; pass closeup_xz in --extra-metrics")
                size, d, target, spp = CLOSE_SIZE, CLOSEUP_SPAN / 2 / math.tan(math.radians(FOV) / 2), hit, a.samples * 2
            else:
                size, d, target, spp = FULL_SIZE, dist, (0, -0.01, 0.825), a.samples
            cam.matrix_world = camera_matrix(target, az, d)
            scene.render.resolution_x, scene.render.resolution_y = size
            scene.cycles.samples = spp
            path = os.path.join(renders, view + ".png")
            scene.render.filepath = path
            ts = time.time()
            bpy.ops.render.render(write_still=True)
            shots.append({"view": view, "file": f"renders/{view}.png", "body_preset": preset, "azimuth_deg": az, "size_px": list(size),
                          "samples": spp, "camera_distance_m": round(d, 3), "render_sec": round(time.time() - ts, 2),
                          **({"garment_max_shape_key_found": morph} if preset != "base" else {})})
            print(f"[render] {view} {shots[-1]['render_sec']}s", flush=True)
        info.update(background_scene_linear=round(bg, 5), scene_grey18_displays_as_srgb=grey18, masked_body_faces_hidden=hidden)
    info.update(blender_version=bpy.app.version_string, look="None", exposure_ev=EXPOSURE_EV, display_device="sRGB", fov_deg=FOV,
                fov_axis="longer frame edge", background_srgb="#6e6e6e", denoise=False, adaptive_threshold=0.01, renders=shots,
                render_total_sec=round(time.time() - t0, 1))
    with open(os.path.join(a.out_dir, "render_info.json"), "w") as f:
        json.dump(info, f, indent=2)


def font(size, bold=False):
    path = f"{gc.GB}/envs/render/fonts/DejaVuSans{'-Bold' if bold else ''}.ttf"
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default(size)


def contact_sheet(out):
    with open(os.path.join(out, "metrics.json")) as f:
        m = json.load(f)
    rd, shots = m["render"], {r["view"]: r for r in m["render"]["renders"]}
    fmt = lambda x, u="", p="": "n/a" if x is None else f"{x:{p}}{u}"
    W, H, PAD, LABEL, COLS = 690, 920, 12, 36, 4
    lines = [
        f"{m['garment_name']}    track {m['track']}    slot {m['slot']}    {m['created_at']}",
        f"tris raw {fmt(m['raw_poly_count'], p=',')} / web {fmt(m['web_poly_count'], p=',')}    clipping base {fmt(m['clipping_pct_base'], ' %', '.3f')}"
        f" / max {fmt(m['clipping_pct_max'], ' %', '.3f')}    peak VRAM {fmt(m['peak_vram_gb'], ' GB')} ({m['peak_vram_source']})"
        f"    render VRAM {fmt(m['vram_render']['peak_vram_gb'], ' GB')}",
        f"roughness median {fmt(m['roughness_median'])}    metallic max {fmt(m['metallic_max'])}    sheen {fmt(m['sheen_weight'])}    side seam ΔE {fmt(m['side_seam_delta_e'])}    "
        f"PBR {', '.join(k for k, v in m['pbr_channels'].items() if v) or 'none'}    temp inputs left {m['temp_input_residuals']}    "
        f"isolation {'clean' if m['isolation_clean'] else 'NOT CLEAN'}    licence flags {', '.join(m['license_flags']) or ('none' if m['licenses_declared'] else 'not declared')}",
        f"FOV {rd['fov_deg']:.0f}°    {rd['view_transform']} ({rd['exposure_ev']:+.2f} EV)    neutral studio HDRI    {rd['cycles_backend']} "
        f"{rd['gpu'][0]}    no denoise    Blender {rd['blender_version']}"]
    head = 28 + 42 * len(lines)
    rows = math.ceil(len(VIEWS) / COLS)
    sheet = Image.new("RGB", (PAD + COLS * (W + PAD), head + rows * (H + LABEL + PAD)), (28, 28, 28))
    d = ImageDraw.Draw(sheet)
    for i, line in enumerate(lines):
        size = 30 if i == 0 else 24
        while d.textlength(line, font=font(size, i == 0)) > sheet.width - 3 * PAD:
            size -= 1
        d.text((PAD + 4, 14 + 42 * i), line, font=font(size, i == 0), fill=(240, 240, 240))
    for i, (view, preset, az) in enumerate(VIEWS):
        x, y = PAD + i % COLS * (W + PAD), head + i // COLS * (H + LABEL + PAD)
        d.text((x + 4, y + 5), f"{view}  ({az:+d}°, {preset})" if az else f"{view}  (0°, {preset})", font=font(20), fill=(225, 225, 225))
        s = shots.get(view)
        if s is None:
            d.text((x + 4, y + LABEL + 20), "not rendered", font=font(20), fill=(200, 120, 120))
            continue
        with Image.open(os.path.join(out, s["file"])) as im:
            im = im.convert("RGB")
            im.thumbnail((W, H), Image.LANCZOS)
            sheet.paste(im, (x + (W - im.width) // 2, y + LABEL + (H - im.height) // 2))
    sheet.save(os.path.join(out, "contact_sheet.png"), optimize=True)
    print(f"[contact_sheet] {sheet.width}x{sheet.height}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment")
    ap.add_argument("--slot", choices=list(CLOSEUP))
    ap.add_argument("--hdri")
    ap.add_argument("--extra-metrics")
    ap.add_argument("--mannequin-dir", default=gc.MANNEQUIN_DIR)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=256, help="full views; the close-up uses twice as many")
    ap.add_argument("--only", help="comma-separated views (quick look)")
    ap.add_argument("--sheet-only", action="store_true")
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    if a.sheet_only:
        return contact_sheet(a.out_dir)
    if not (a.garment and a.slot and a.hdri):
        ap.error("--garment, --slot and --hdri are required")
    render(a)


if __name__ == "__main__":
    main()
