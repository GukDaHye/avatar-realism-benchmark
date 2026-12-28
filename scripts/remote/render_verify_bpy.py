#!/usr/bin/env python3
"""Fixed-camera verification renders (headless bpy, Cycles OPTIX/CUDA). Run under gpu_lock.sh.

The asset's own materials are rendered untouched, except the per-framing texture mode:
full_body uses 2K copies of larger textures and disables micro-normal; everything else uses originals.
Azimuth: 0 = front, + = camera moves toward subject-left (+X). left45 (-45) therefore shows the
subject's right cheek (viewer-left, the mole side); side (+90) shows the left profile.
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
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_common as vc  # noqa: E402

FOV = 40.0  # degrees, along the longer frame edge
ANGLES = {"front": 0, "left45": -45, "right45": 45, "side": 90}
VIEW_PREFERENCE = ["ACES 2.0", "ACES 1.3", "ACES", "Filmic", "AgX"]
BG_SRGB = 0x6E
EXPOSURE_EV = 0.75  # ACES 2.0 shows scene grey 0.18 at sRGB 89; this puts it near 118


def plan(mode, an, neck_z):
    """Shots: name -> framing, azimuth, target point, frame size (px), px/mm, texture mode."""
    ex, ey, ez = an["eye_mid"]
    crown, floor = an["crown_z"], an["floor_z"]
    shots = []

    def add(framing, name, az, target, size, ppm, tex="4k", elev=0, hdri_rot=0):
        shots.append(dict(framing=framing, angle=name, azimuth_deg=az, elevation_deg=elev, target=Vector(target),
                          size=size, px_per_mm=ppm, texture_mode=tex, hdri_rotation_deg=hdri_rot))

    face = (ex, ey + 0.020, ez - 0.030)
    for n, az in ANGLES.items():
        add("face_closeup", n, az, face, (1179, 1572), 7.9)
    if mode == "head":
        for n, az in ANGLES.items():
            add("upper_body", n, az, (ex, ey + 0.085, (crown + max(floor, crown - 0.36)) / 2), (1179, 1572), 3.9)
        add("lighting_rotation", "front_hdri90", 0, face, (1179, 1572), 7.9, hdri_rot=90)
    else:
        for n, az in ANGLES.items():
            add("upper_body", n, az, (ex, ey + 0.085, crown + 0.020 - 2556 / 3.9 / 2000), (1917, 2556), 3.9)
        # 1/8 rule: 220 mm head at 1.5 px/mm = 330 px of 2640; 2800 leaves room for the near foot at 45 deg.
        # Taller subjects are scaled to fit.
        ppm = min(1.5, 2800 / ((crown - floor) * 1000 * 1.08))
        for n, az in ANGLES.items():
            add("full_body", n, az, (ex, ey + 0.085, (crown + floor) / 2), (2160, 2800), ppm, "2k")
        z = neck_z if neck_z is not None else ez - 0.17
        for n in ("front", "left45"):
            add("neck_closeup", n, ANGLES[n], (ex, ey + 0.085, z), (1179, 1572), 7.9)
    rx, ry, rz = an["eye_right"]
    add("detail_crop", "right_cheek_eye_nose", -25, (rx + 0.003, ry, rz - 0.017), (1512, 1512), 18.0)
    return shots


def set_enum(owner, prop, wanted):
    for w in wanted:
        try:
            setattr(owner, prop, w)
            return w
        except TypeError:
            continue
    raise SystemExit(f"none of {wanted} available for {prop}")


def available_transforms(vs):
    # The RNA enum is dynamic and lists only 'NONE'; the assignment error lists the real items.
    try:
        vs.view_transform = "__query__"
    except TypeError as e:
        return [x.strip(" '\"") for x in str(e).split("not found in (", 1)[-1].rstrip(") \n").split(",")]
    return []


def background_level(scene, tmp):
    """Scene-linear grey that the active view transform displays as BG_SRGB."""
    n = 4096
    ramp = np.geomspace(0.005, 4, n).astype(np.float32)
    px = np.ones((4, n, 4), np.float32)
    px[..., :3] = ramp[None, :, None]
    im = bpy.data.images.new("bg_ramp", n, 4, float_buffer=True, is_data=False)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(px.ravel())
    path = os.path.join(tmp, "_bg_ramp.png")
    im.save_render(path, scene=scene)
    with Image.open(path) as p:
        shown = np.asarray(p.convert("RGB"))[1, :, 1].astype(int)
    os.remove(path)
    bpy.data.images.remove(im)
    hit = np.where(shown == BG_SRGB)[0]
    if not len(hit):
        raise SystemExit("background grey not reachable with this view transform")
    return float(ramp[hit[len(hit) // 2]]), int(shown[np.abs(ramp - 0.18).argmin()])


def make_world(scene, hdri, bg):
    w = bpy.data.worlds.new("verify_world")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    coord, mapping, env = N("ShaderNodeTexCoord"), N("ShaderNodeMapping"), N("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(hdri)
    env.image.colorspace_settings.name = "Linear Rec.709"
    light, cam, path, mix, out = (N("ShaderNodeBackground"), N("ShaderNodeBackground"), N("ShaderNodeLightPath"),
                                  N("ShaderNodeMixShader"), N("ShaderNodeOutputWorld"))
    cam.inputs["Color"].default_value = (bg, bg, bg, 1)
    L = nt.links.new
    L(coord.outputs["Generated"], mapping.inputs["Vector"])
    L(mapping.outputs["Vector"], env.inputs["Vector"])
    L(env.outputs["Color"], light.inputs["Color"])
    L(path.outputs["Is Camera Ray"], mix.inputs[0])
    L(light.outputs[0], mix.inputs[1])
    L(cam.outputs[0], mix.inputs[2])
    L(mix.outputs[0], out.inputs["Surface"])
    return mapping


def all_trees():
    return [m.node_tree for m in bpy.data.materials if m.node_tree] + \
           [g for g in bpy.data.node_groups if g.bl_idname == "ShaderNodeTree"]


class TextureMode:
    def __init__(self):
        self.images = [(n, n.image) for t in all_trees() for n in t.nodes
                       if n.type == "TEX_IMAGE" and n.image and max(n.image.size) > 0]
        self.micro = [(n, n.inputs["Strength"].default_value) for t in all_trees() for n in t.nodes
                      if n.type in ("NORMAL_MAP", "BUMP")
                      and "micro" in (n.name + n.label).lower() and not n.inputs["Strength"].is_linked]
        self.small = {}
        self.mode = "4k"

    def set(self, mode):
        if mode == self.mode:
            return
        for n, im in self.images:
            if mode == "2k" and max(im.size) > 2048:
                if im.name not in self.small:
                    c = im.copy()
                    s = 2048 / max(im.size)
                    c.scale(max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s)))
                    c.pack()  # Cycles re-reads unpacked file images from disk at full size
                    self.small[im.name] = c
                n.image = self.small[im.name]
            else:
                n.image = im
        for n, s in self.micro:
            n.inputs["Strength"].default_value = 0.0 if mode == "2k" else s
        self.mode = mode

    def max_res(self):
        return max((max(n.image.size) for n, _ in self.images), default=0)


def face_orbit_distance(v, an, target, size):
    """Camera-to-target distance at which the front silhouette of the face (ears excluded) fills 90 % of the width."""
    ex, ey, ez = an["eye_mid"]
    face = v[(v[:, 1] < ey + 0.055) & (v[:, 2] > ez - 0.11) & (v[:, 2] < ez + 0.02) & (np.abs(v[:, 0] - ex) < 0.12)]
    if len(face) < 50:
        return None, None
    f = max(size) / 2 / math.tan(math.radians(FOV) / 2)
    half = np.abs(face[:, 0] - ex)
    return float((target[1] - face[:, 1] + f * half / (0.45 * size[0])).max()), float(half.max() * 2000)


def place_camera(cam, shot, bvh, orbit=None):
    """Put the median visible surface at the distance where px_per_mm holds.

    With orbit set, use that fixed target distance instead. Returns camera distance to the median
    surface and the px/mm that results there."""
    az, el = math.radians(shot["azimuth_deg"]), math.radians(shot["elevation_deg"])
    out = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))  # target -> camera
    rot = out.to_track_quat("Z", "Y").to_matrix()
    right, up = rot.col[0], rot.col[1]
    w, h = (s / shot["px_per_mm"] / 1000 for s in shot["size"])
    depth = []
    for i in np.linspace(-0.45, 0.45, 41):
        for j in np.linspace(-0.45, 0.45, 41):
            o = shot["target"] + right * (i * w) + up * (j * h) + out * 3
            hit = bvh.ray_cast(o, -out)
            if hit[0] is not None:
                depth.append(3 - hit[3])
    offset = float(np.median(depth)) if depth else 0.0
    dist = max(w, h) / 2 / math.tan(math.radians(FOV) / 2)
    focal = max(shot["size"]) / 2 / math.tan(math.radians(FOV) / 2)
    if orbit:
        dist = orbit - offset
    cam.matrix_world = Matrix.Translation(shot["target"] + out * (offset + dist)) @ rot.to_4x4()
    cam.data.clip_start, cam.data.clip_end = 0.005, 100
    return dist, focal / dist / 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--textures")
    ap.add_argument("--hdri", required=True)
    ap.add_argument("--mesh-metrics", required=True, help="output of verify_mesh_metrics.py (anchors, neck seam)")
    ap.add_argument("--mode", choices=["head", "full"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--only", help="comma-separated framings, for quick iteration")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.mesh_metrics) as f:
        mm = json.load(f)

    vc.load_asset(a.input, a.textures)
    scene = bpy.context.scene
    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA", "LIGHT_PROBE"):
            bpy.data.objects.remove(o)

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend = None
    for b in ("OPTIX", "CUDA"):
        prefs.compute_device_type = b
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == b]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == b
            backend = b
            break
    if not backend:
        raise SystemExit("no OPTIX/CUDA device: refusing to fall back to CPU")
    c = scene.cycles
    c.device = "GPU"
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = a.samples, True, 0.01
    c.use_denoising = False  # a denoiser would erase the pores and micro-relief being judged
    c.seed = 0
    c.max_bounces, c.transparent_max_bounces = 12, 32
    r = scene.render
    r.film_transparent, r.use_border, r.use_compositing, r.use_sequencer = False, False, False, False
    r.resolution_percentage, r.pixel_aspect_x, r.pixel_aspect_y = 100, 1, 1
    r.dither_intensity = 0
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "8"
    vs = scene.view_settings
    scene.display_settings.display_device = "sRGB"
    options = available_transforms(vs)
    chosen = set_enum(vs, "view_transform", VIEW_PREFERENCE)
    vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping = "None", EXPOSURE_EV, 1.0, False
    bg, grey18 = background_level(scene, a.out_dir)
    mapping = make_world(scene, a.hdri, bg)

    v, t, *_ = vc.scene_soup(evaluated=True)
    bvh = BVHTree.FromPolygons(v.astype(float).tolist(), t.tolist())
    cam = bpy.data.objects.new("verify_cam", bpy.data.cameras.new("verify_cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit, cam.data.angle = "AUTO", math.radians(FOV)

    tex = TextureMode()
    neck_z = (mm.get("neck") or {}).get("seam_z_m")
    shots = plan(a.mode, mm["anchors"], neck_z)
    if a.only:
        shots = [s for s in shots if s["framing"] in a.only.split(",")]
    face = next((s for s in shots if s["framing"] == "face_closeup"), None)
    orbit, face_mm = face_orbit_distance(v, mm["anchors"], face["target"], face["size"]) if face else (None, None)
    rendered = []
    for s in sorted(shots, key=lambda s: s["texture_mode"] == "2k"):
        tex.set(s["texture_mode"])
        r.resolution_x, r.resolution_y = s["size"]
        mapping.inputs["Rotation"].default_value = (0, 0, math.radians(s["hdri_rotation_deg"]))
        dist, ppm = place_camera(cam, s, bvh, orbit if s["px_per_mm"] == 7.9 and s["azimuth_deg"] == 0
                                 and s["framing"] != "neck_closeup" else None)
        name = f"{s['framing']}_{s['angle']}.png"
        r.filepath = os.path.join(a.out_dir, name)
        c.samples = a.samples if s["framing"] not in ("full_body", "upper_body") else max(1, a.samples // 2)
        ts = time.time()
        bpy.ops.render.render(write_still=True)
        with Image.open(r.filepath) as im:
            px = np.asarray(im.convert("RGB")).astype(int)
        subject = (np.abs(px - BG_SRGB).max(2) > 1)
        rows, cols = np.where(subject.any(1))[0], np.where(subject.any(0))[0]
        rendered.append({
            "file": f"renders/{name}", "framing": s["framing"], "angle": s["angle"],
            "azimuth_deg": s["azimuth_deg"], "size_px": list(s["size"]), "px_per_mm_nominal": round(s["px_per_mm"], 3), "px_per_mm": round(ppm, 2),
            "camera_distance_mm": round(dist * 1000, 1), "fov_deg": FOV,
            "hdri_rotation_deg": s["hdri_rotation_deg"],
            "texture_mode": s["texture_mode"], "max_texture_px": tex.max_res(),
            "micro_normal_active": bool(tex.micro) and s["texture_mode"] != "2k",
            "subject_bbox_px": [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])] if len(rows) else None,
            "subject_pixel_pct": round(float(subject.mean() * 100), 2),
            "clipped_white_pct": round(float((px.min(2) >= 254).mean() * 100), 3),
            "samples": c.samples, "render_sec": round(time.time() - ts, 2)})
        print(f"[render] {name} {rendered[-1]['render_sec']}s subject={rendered[-1]['subject_pixel_pct']}%", flush=True)

    info = {
        "blender_version": bpy.app.version_string, "cycles_backend": backend,
        "gpu": [d.name for d in gpus], "samples": a.samples, "adaptive_threshold": 0.01, "denoise": False,
        "view_transform": chosen, "view_transforms_available": options, "look": "None",
        "exposure_ev": EXPOSURE_EV, "display_device": "sRGB", "scene_grey18_displays_as_srgb": grey18,
        "fov_deg": FOV, "fov_axis": "longer frame edge",
        "background_srgb": "#6e6e6e", "background_scene_linear": round(bg, 5),
        "px_per_mm_plane": "median depth of the visible surface inside the frame",
        "face_closeup_rule": "front: face silhouette without ears = 90 % of frame width; other angles: 7.9 px/mm",
        "face_width_mm": round(face_mm, 1) if face_mm else None,
        "angle_convention": "azimuth + = camera toward subject-left; left45 shows subject-right cheek",
        "micro_normal_nodes": [n.name for n, _ in tex.micro],
        "render_total_sec": round(time.time() - t0, 1), "renders": rendered}
    with open(os.path.join(a.out_dir, "render_info.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
