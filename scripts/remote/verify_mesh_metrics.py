#!/usr/bin/env python3
"""Quantitative mesh / UV / texture / shader metrics for a .glb or .blend. CPU only, needs bpy.

Reports facts. Range comparisons against skin_spec.json are listed, never turned into a gate verdict.
"""
import argparse
import json
import os
import re
import sys

import bpy
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_common as vc  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CORE_MAPS = ["bare_albedo", "composite_albedo", "macro_normal", "micro_normal_tile",
             "roughness_map", "sss_weight_map", "specular_map"]
CORE_MASKS = ["mole_mask", "blemish_mask", "redness_mask", "dark_circle_mask", "tzone_oil_mask",
              "pore_wrinkle_mask", "lip_mask"]
INPUTS = {"base_color": "Base Color", "roughness": "Roughness", "ior": "IOR", "normal": "Normal",
          "specular_ior_level": "Specular IOR Level", "subsurface_weight": "Subsurface Weight",
          "subsurface_scale_m": "Subsurface Scale", "subsurface_radius_rgb": "Subsurface Radius",
          "sheen_weight": "Sheen Weight", "sheen_tint": "Sheen Tint", "sheen_roughness": "Sheen Roughness",
          "coat_weight": "Coat Weight", "coat_roughness": "Coat Roughness",
          "transmission_weight": "Transmission Weight", "metallic": "Metallic"}
ZONES = [("eyeball_cornea", r"cornea"), ("iris", r"iris|pupil"),
         ("eyeball_sclera", r"sclera|eyeball|(^|[^a-z])eyes?($|[^a-z])"),
         ("mouth_interior", r"teeth|gum|tongue|mouth"),
         ("lips", r"(^|[^a-z])lips?($|[^a-z])"), ("scalp_bald", r"scalp"),
         ("facial_skin", r"skin|face|head|body|neck")]


def zone_of(name):
    n = name.lower().replace("_", " ")
    return next((z for z, pat in ZONES if re.search(pat, n)), "other")


def upstream(socket, seen=None):
    """Image names and node types feeding a socket (group nodes included)."""
    images, types = set(), set()
    seen = set() if seen is None else seen
    for link in socket.links:
        node = link.from_node
        if node.as_pointer() in seen:
            continue
        seen.add(node.as_pointer())
        types.add(node.bl_idname)
        if getattr(node, "image", None):
            images.add(node.image.name)
        socks = list(node.inputs)
        if node.type == "GROUP" and node.node_tree:
            socks += [s for n in node.node_tree.nodes if n.type == "GROUP_OUTPUT" for s in n.inputs]
        for s in socks:
            i, ty = upstream(s, seen)
            images |= i
            types |= ty
    return images, types


def principled_nodes(tree, seen=None):
    seen = set() if seen is None else seen
    if tree is None or tree.as_pointer() in seen:
        return []
    seen.add(tree.as_pointer())
    out = []
    for n in tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            out.append(n)
        elif n.type == "GROUP":
            out += principled_nodes(n.node_tree, seen)
    return out


def inspect_material(mat):
    shaders = []
    for n in principled_nodes(mat.node_tree):
        d = {"node": n.name}
        for key, name in INPUTS.items():
            s = n.inputs.get(name)
            if s is None:
                continue
            if s.is_linked:
                im, ty = upstream(s)
                d[key] = {"linked": True, "images": sorted(im), "node_types": sorted(ty)}
            elif key != "normal":
                x = s.default_value
                d[key] = [round(float(c), 5) for c in x] if hasattr(x, "__len__") else round(float(x), 5)
        shaders.append(d)
    return {"zone": zone_of(mat.name), "principled_shaders": shaders}


def uv_metrics():
    """UV coverage per material. The headline values are those of the largest material by area."""
    res, per = 2048, {}
    for ob in vc.render_meshes():
        v, t, m, loops = vc.mesh_arrays(ob)
        area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1) / 2
        layer = next((u for u in ob.data.uv_layers if u.active_render), None)
        uv = None
        if layer:
            uv = np.empty(len(ob.data.loops) * 2, np.float32)
            layer.uv.foreach_get("vector", uv)
            uv = uv.reshape(-1, 2)[loops]
        for i in np.unique(m):
            slot = ob.material_slots[i].material if i < len(ob.material_slots) else None
            r = per.setdefault(slot.name if slot else f"{ob.name}:none",
                               {"area": 0.0, "corners": 0, "oob": 0, "no_uv": 0, "im": None})
            sel = m == i
            r["area"] += float(np.nansum(area[sel]))
            if uv is None:
                r["no_uv"] += int(sel.sum())
                continue
            q = uv[sel]
            r["corners"] += q.shape[0] * 3
            r["oob"] += int((~np.isfinite(q) | (q < -1e-5) | (q > 1 + 1e-5)).any(-1).sum())
            r["im"] = r["im"] or Image.new("1", (res, res))
            draw = ImageDraw.Draw(r["im"])
            for poly in np.nan_to_num(q) * res:
                draw.polygon([tuple(p) for p in poly], fill=1)
    out = {}
    for name, r in per.items():
        out[name] = {"surface_area_m2": round(r["area"], 6), "triangles_without_uv": r["no_uv"],
                     "uv_coverage_pct": round(float(np.asarray(r["im"]).mean() * 100), 3) if r["im"] else None,
                     "uv_out_of_bounds_pct": round(100 * r["oob"] / r["corners"], 4) if r["corners"] else None}
    main = max(out, key=lambda k: out[k]["surface_area_m2"])
    corners = sum(r["corners"] for r in per.values())
    return {"uv_coverage_pct": out[main]["uv_coverage_pct"], "uv_coverage_material": main,
            "uv_out_of_bounds_pct": round(100 * sum(r["oob"] for r in per.values()) / corners, 4) if corners else None,
            "uv_per_material": out}


def srgb_linear_to_lab(rgb):
    m = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    x = np.asarray(rgb) @ m.T / np.array([.95047, 1, 1.08883])
    f = np.where(x > (6 / 29) ** 3, np.cbrt(x), x / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e_2000(a, b):
    L1, a1, b1 = np.moveaxis(np.asarray(a, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(b, float), -1, 0)
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm**7 / (cm**7 + 25.0**7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = (h2 - h1 + 180) % 360 - 180
    dh = np.where(c1 * c2 == 0, 0, dh)
    dH = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    L, c = (L1 + L2) / 2, (c1 + c2) / 2
    hm = np.where(np.abs(h1 - h2) <= 180, (h1 + h2) / 2, (h1 + h2 + 360) / 2 % 360)
    hm = np.where(c1 * c2 == 0, h1 + h2, hm)
    r = np.radians
    T = 1 - .17 * np.cos(r(hm - 30)) + .24 * np.cos(r(2 * hm)) + .32 * np.cos(r(3 * hm + 6)) - .2 * np.cos(r(4 * hm - 63))
    sl = 1 + .015 * (L - 50) ** 2 / np.sqrt(20 + (L - 50) ** 2)
    sc, sh = 1 + .045 * c, 1 + .015 * c * T
    rt = -2 * np.sqrt(c**7 / (c**7 + 25.0**7)) * np.sin(r(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    x, y, z = (L2 - L1) / sl, (c2 - c1) / sc, dH / sh
    return np.sqrt(x**2 + y**2 + z**2 + rt * y * z)


def neck_colour(seam, v):
    """Albedo difference across the seam. Cycles (CPU) bakes diffuse colour to a colour attribute,
    so any node graph is evaluated, without lighting."""
    from scipy.spatial import cKDTree
    pts = seam["points"]
    dist, near = cKDTree(pts).query(v)
    centre = pts.mean(0)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    # Sheen and coat attenuate the diffuse layer below them; switch them off to compare base colour.
    for mat in {m for o in vc.render_meshes() for m in o.data.materials if m}:
        for node in principled_nodes(mat.node_tree):
            for key in ("Sheen Weight", "Coat Weight"):
                for link in list(node.inputs[key].links):
                    node.id_data.links.remove(link)
                node.inputs[key].default_value = 0
    cols = np.full((len(v), 3), np.nan)
    off = 0
    for ob in vc.render_meshes():
        n = len(ob.data.vertices)
        if dist[off:off + n].min() < 0.03 and ob.data.materials:
            attr = ob.data.color_attributes.new("verify_bake", "FLOAT_COLOR", "POINT")
            ob.data.color_attributes.active_color = attr
            for o in scene.objects:
                o.select_set(False)
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, target="VERTEX_COLORS")
            c = np.empty(n * 4, np.float32)
            ob.data.color_attributes["verify_bake"].data.foreach_get("color", c)
            cols[off:off + n] = c.reshape(-1, 4)[:, :3]
        off += n
    ok = np.isfinite(cols).all(1) & (dist < 0.015) & (dist > 0.0005)
    if seam["head"] != seam["body"]:
        up, down = ok & (seam["comp"] == seam["head"]), ok & (seam["comp"] == seam["body"])
    else:
        up, down = ok & (v[:, 2] > pts[near, 2]), ok & (v[:, 2] < pts[near, 2])
    ang = ((np.degrees(np.arctan2(v[:, 0] - centre[0], -(v[:, 1] - centre[1]))) + 360) % 360 // 15).astype(int)
    de, bins = [], []
    for k in range(24):
        a, b = up & (ang == k), down & (ang == k)
        if a.sum() >= 2 and b.sum() >= 2:
            la, lb = srgb_linear_to_lab(cols[a].mean(0)), srgb_linear_to_lab(cols[b].mean(0))
            de.append(float(delta_e_2000(la, lb)))
            bins.append(k * 15)
    if len(de) < 12:
        return {"neck_color_delta_e": None, "error": f"only {len(de)}/24 sectors around the neck had samples"}
    return {"neck_color_delta_e": round(max(de), 3), "delta_e_mean": round(float(np.mean(de)), 3),
            "delta_e_worst_azimuth_deg": bins[int(np.argmax(de))], "sectors": len(de),
            "definition": "max over 15-degree sectors of dE2000 between mean albedo within 15 mm above and below"}


def sample_input(material, socket):
    """Values an image texture gives a scalar shader input on the surface that uses it (at the vertices).

    Only for a data image wired straight into the input; returns None for anything more complex.
    """
    mat = bpy.data.materials[material]
    out = []
    for node in principled_nodes(mat.node_tree):
        link = node.inputs[socket].links
        src = link[0].from_node if link else None
        if not src or src.type != "TEX_IMAGE" or not src.image or src.inputs["Vector"].is_linked \
                or link[0].from_socket.name != "Color" or src.image.colorspace_settings.name != "Non-Color":
            return None
        w, h = src.image.size
        px = np.empty(w * h * src.image.channels, np.float32)
        src.image.pixels.foreach_get(px)
        px = px.reshape(h, w, -1)[..., 0]
        for ob in vc.render_meshes():
            slots = [i for i, s in enumerate(ob.material_slots) if s.material == mat]
            layer = next((u for u in ob.data.uv_layers if u.active_render), None)
            if not slots or not layer:
                continue
            _, _, m, loops = vc.mesh_arrays(ob)
            uv = np.empty(len(ob.data.loops) * 2, np.float32)
            layer.uv.foreach_get("vector", uv)
            q = uv.reshape(-1, 2)[loops[np.isin(m, slots)].ravel()]
            out.append(px[np.clip((q[:, 1] * h).astype(int), 0, h - 1), np.clip((q[:, 0] * w).astype(int), 0, w - 1)])
    if not out:
        return None
    x = np.concatenate(out)
    return {"p1": round(float(np.percentile(x, 1)), 4), "mean": round(float(x.mean()), 4),
            "p99": round(float(np.percentile(x, 99)), 4), "samples": int(len(x))}


def spec_ranges(materials, spec):
    rows = []
    zones = dict(spec.get("pbr_zones", {}))
    keys = ["roughness", "subsurface_weight", "subsurface_scale_m", "specular_ior_level", "ior",
            "sheen_weight", "sheen_roughness", "coat_weight", "coat_roughness"]
    for name, m in materials.items():
        z = zones.get(m["zone"])
        for sh in m["principled_shaders"] if z else []:
            for key in keys:
                want = z.get(key)
                if key == "roughness" and want is None and "roughness_cheek" in z:
                    want = [min(z[k][0] for k in z if k.startswith("roughness_")),
                            max(z[k][1] for k in z if k.startswith("roughness_"))]
                if want is None or key not in sh:
                    continue
                lo, hi = want if isinstance(want, list) else (want, want)
                val, ok = sh[key], None
                if isinstance(val, dict):
                    val = {**val, "measured": sample_input(name, INPUTS[key])}
                    if val["measured"]:
                        ok = bool(lo - 0.002 <= val["measured"]["p1"] and val["measured"]["p99"] <= hi + 0.002)
                else:
                    ok = bool(lo - 1e-4 <= val <= hi + 1e-4)
                rows.append({"material": name, "zone": m["zone"], "input": key, "spec": [lo, hi], "value": val,
                             "in_range": ok})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--textures")
    ap.add_argument("--spec")
    ap.add_argument("--mode", choices=["head", "full"], default="head")
    ap.add_argument("--neck-z", type=float, help="override the seam height (metres) on shared-topology meshes")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    missing = vc.load_asset(a.input, a.textures)
    v, t, objs, mats = vc.scene_soup()
    finite = np.isfinite(v).all(1)
    ev, et, eobjs, emats = vc.scene_soup(evaluated=True)
    good = ev[np.isfinite(ev).all(1)]
    lo, hi = good.min(0), good.max(0)
    # Exporters split vertices along UV/normal seams; exact-position duplicates count once.
    welded = len(np.unique(v[finite], axis=0))
    anchors = vc.head_anchors(ev, et, eobjs, emats)

    tex, tex_err = {}, {}
    for root, _, files in os.walk(a.textures or ""):
        for f in sorted(files):
            if f.lower().endswith(vc.IMAGE_EXT):
                p = os.path.join(root, f)
                rel = os.path.relpath(p, a.textures)
                try:
                    if f.lower().endswith(".exr"):
                        im = bpy.data.images.load(p)
                        tex[rel] = list(im.size)
                        bpy.data.images.remove(im)
                    else:
                        with Image.open(p) as im:
                            tex[rel] = list(im.size)
                except Exception as e:
                    tex_err[rel] = str(e)
    used = {m.name: m for o in vc.render_meshes() for m in o.data.materials if m}
    materials = {n: inspect_material(m) for n, m in used.items()}
    shader_images = set()
    for m in materials.values():
        for sh in m["principled_shaders"]:
            for x in sh.values():
                if isinstance(x, dict):
                    shader_images |= set(x["images"])
    embedded = {im.name: list(im.size) for im in bpy.data.images if im.name in shader_images}

    spec = {}
    if a.spec:
        with open(a.spec) as f:
            spec = json.load(f)
    layers = spec.get("layer_architecture", {})
    files = [os.path.splitext(os.path.basename(p))[0].lower() for p in tex]
    in_shader = [n.lower() for n in embedded]

    def presence(name):
        return {"file": any(name in f for f in files), "used_in_shader": any(name in f for f in in_shader)}

    masks = list(dict.fromkeys(CORE_MASKS + layers.get("required_masks", [])
                               + [f for f in files if f.endswith("_mask")]))
    maps = list(dict.fromkeys(CORE_MAPS + layers.get("required_maps", [])))

    def active(key, zones=None):
        """Highest constant value, or 'mapped' if any shader drives the input with nodes."""
        best = None
        for m in materials.values():
            if zones and m["zone"] not in zones:
                continue
            for sh in m["principled_shaders"]:
                x = sh.get(key)
                if isinstance(x, dict):
                    return "mapped"
                if x is not None and not isinstance(x, list):
                    best = x if best is None else max(best, x)
        return best

    skin, eye = ("facial_skin", "scalp_bald"), ("eyeball_cornea",)
    if not any(m["zone"] in eye for m in materials.values()):
        eye = ("eyeball_sclera", "iris")  # single-surface eye without a separate cornea
    out = {
        "mode": a.mode, "input": os.path.basename(a.input),
        "vertex_count": welded, "vertex_count_raw": int(len(v)), "poly_count": int(len(t)),
        "render_poly_count": int(len(et)), "nan_vertices": int((~finite).sum()),
        "bbox_m": {"min": [round(float(x), 5) for x in lo], "max": [round(float(x), 5) for x in hi],
                   "size": [round(float(x), 5) for x in hi - lo], "axes": "Blender: +X subject-left, -Y front, +Z up"},
        "objects": {o.name: len(o.data.polygons) for o in vc.render_meshes()},
        "anchors": anchors, **uv_metrics(),
        "texture_resolutions": tex, "texture_read_errors": tex_err,
        "shader_image_resolutions": embedded, "missing_images": missing,
        "pbr_channels": {
            "maps": {n: presence(n) for n in maps}, "element_masks": {n: presence(n) for n in masks},
            "shader": {"skin_subsurface_weight": active("subsurface_weight", skin),
                       "skin_sheen_weight": active("sheen_weight", skin),
                       "skin_roughness": active("roughness", skin),
                       "skin_normal_linked": active("normal", skin) == "mapped",
                       "eye_zones_measured": list(eye),
                       "eye_coat_weight": active("coat_weight", eye),
                       "eye_coat_roughness": active("coat_roughness", eye),
                       "eye_roughness": active("roughness", eye)},
            "materials": materials},
        "spec_range_check": spec_ranges(materials, spec) if spec else None,
        "neck_seam_gap_mm": None, "neck_color_delta_e": None, "neck": None,
    }
    if a.mode == "full":
        info, seam = vc.neck_seam(ev, et, emats, anchors, a.neck_z)
        if seam:
            if len(ev) == len(v):
                info["colour"] = neck_colour(seam, v)
            else:
                info["colour"] = {"neck_color_delta_e": None,
                                  "error": "modifiers change the vertex count; apply them before verifying"}
            out["neck_color_delta_e"] = info["colour"]["neck_color_delta_e"]
        out["neck_seam_gap_mm"], out["neck"] = info["neck_seam_gap_mm"], info
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[mesh_metrics] verts={welded} tris={len(t)} uv={out['uv_coverage_pct']}% -> {a.out_json}")


if __name__ == "__main__":
    main()
