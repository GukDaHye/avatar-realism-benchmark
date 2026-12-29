#!/usr/bin/env python3
"""Measure a fitted garment against specs/garment_contract.json. CPU only, render-python. Never a verdict.

  verify_garment_metrics.py --garment fitted.blend --web-glb web.glb --contract specs/garment_contract.json
                            --out-json metrics.json [--extra-metrics extra.json] [--slot top] [--fabric cotton_shirt]

Clipping: for every exterior body vertex a ray goes INWARD along the vertex normal, up to half the local body
thickness. Garment surface found there lies inside the body, so the skin sticks through the garment at that vertex.
This does not depend on garment normals and works for single-layer and solid garments. The denominator is the coverage
band: body vertices with garment directly outside them (<= 150 mm) plus the penetrating ones, minus masked vertices.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "remote")]
import garment_common as gc  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from verify_mesh_metrics import delta_e_2000, srgb_linear_to_lab  # noqa: E402

COVER_M = 0.150
# Tokens, not substrings: "NCSA" is a permissive licence, "CC-BY-NC-4.0" is not.
NC_RE = re.compile(r"(?<![A-Za-z])NC(?![A-Za-z])|non[\s_-]*commercial|research[\s_-]*only", re.I)
KR_RE = re.compile(r"hunyuan|tencent|korea[\s_-]*(excluded|restricted|not[\s_-]*(allowed|permitted))|(exclud|except|outside)\w*[^.;]{0,40}korea", re.I)


# --- clipping ---------------------------------------------------------------------------------------------------------
def clipping(body, gv, gt, masked=None):
    tree = BVHTree.FromPolygons(np.asarray(gv, float).tolist(), np.asarray(gt).tolist())
    skin = BVHTree.FromPolygons(body.v.tolist(), body.quads.tolist())
    lo, hi = np.min(gv, 0) - COVER_M, np.max(gv, 0) + COVER_M
    ids = body.surface[((body.v[body.surface] > lo) & (body.v[body.surface] < hi)).all(1)]
    inside, covered, depth = np.zeros(len(body.v), bool), np.zeros(len(body.v), bool), np.zeros(len(body.v))
    for i in ids:
        p, n = Vector(body.v[i]), Vector(body.n[i])
        back = skin.ray_cast(p - n * 1e-4, -n, 0.6)[3]
        hit = tree.ray_cast(p, -n, (back if back else 0.15) / 2)
        if hit[0] is not None:
            inside[i], depth[i] = True, hit[3]
            continue
        out = tree.ray_cast(p, n, COVER_M)
        if out[0] is not None:
            # Skip garment that belongs to another body part, e.g. the torso side seen from the inner forearm.
            covered[i] = skin.find_nearest(out[0])[3] >= 0.5 * out[3] - 1e-4
    band = inside | covered
    keep = np.ones(len(body.v), bool)
    if masked is not None and len(masked):
        keep[np.asarray(masked, int)] = False
    pct = lambda k: round(100 * float((inside & k).sum()) / max(int((band & k).sum()), 1), 4)
    out = {"clipping_pct": pct(keep) if (band & keep).any() else None, "clipping_pct_without_mask": pct(band) if band.any() else None,
           "penetrating_vertices": int((inside & keep).sum()), "coverage_band_vertices": int((band & keep).sum()),
           "masked_vertices_in_band": int((band & ~keep).sum()),
           "max_penetration_mm": round(float(depth[inside & keep].max() * 1000), 2) if (inside & keep).any() else 0.0}
    names = np.array(body.joint_names)[body.dom[inside & keep]]
    out["penetrating_by_joint"] = {str(k): int(c) for k, c in zip(*np.unique(names, return_counts=True))}
    return out


# --- materials --------------------------------------------------------------------------------------------------------
def image_pixels(im, cache={}):
    if im.name not in cache:
        px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
        im.pixels.foreach_get(px)
        cache[im.name] = px.reshape(im.size[1], im.size[0], im.channels)
    return cache[im.name]


def evaluate(sock, uv):
    """Scalar value of an input at UV samples. Follows image, separate, mapping and math nodes; None if it cannot."""
    if not sock.is_linked:
        v = sock.default_value
        return np.full(len(uv), float(v) if isinstance(v, (int, float)) else float(np.mean(v[:3])))
    link = sock.links[0]
    n = link.from_node
    if n.type == "SEPARATE_COLOR":
        c = {"Red": 0, "Green": 1, "Blue": 2}[link.from_socket.name]
        src = n.inputs[0]
        if src.is_linked and src.links[0].from_node.type == "TEX_IMAGE":
            return sample(src.links[0].from_node, uv, c)
        return None if src.is_linked else np.full(len(uv), src.default_value[c])
    if n.type == "TEX_IMAGE":
        return sample(n, uv, None)
    if n.type == "MATH" and n.operation in ("MULTIPLY", "ADD", "SUBTRACT"):
        a, b = evaluate(n.inputs[0], uv), evaluate(n.inputs[1], uv)
        if a is None or b is None:
            return None
        r = {"MULTIPLY": a * b, "ADD": a + b, "SUBTRACT": a - b}[n.operation]
        return np.clip(r, 0, 1) if n.use_clamp else r
    if n.type == "MAP_RANGE" and n.data_type == "FLOAT" and n.interpolation_type == "LINEAR":
        x, a, b, c, d = (evaluate(n.inputs[i], uv) for i in range(5))
        if any(k is None for k in (x, a, b, c, d)):
            return None
        t = (x - a) / np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)
        return c + (np.clip(t, 0, 1) if n.clamp else t) * (d - c)
    return None


def sample(node, uv, channel):
    if not node.image or not node.image.size[0]:
        return None
    v = node.inputs["Vector"]
    if v.is_linked and v.links[0].from_node.type == "MAPPING":
        m = v.links[0].from_node
        uv = uv * np.array(m.inputs["Scale"].default_value[:2]) + np.array(m.inputs["Location"].default_value[:2])
    px = image_pixels(node.image)
    h, w = px.shape[:2]
    p = px[np.floor(uv[:, 1] % 1 * h).astype(int) % h, np.floor(uv[:, 0] % 1 * w).astype(int) % w]
    return p[:, channel] if channel is not None else p[:, :3].mean(1)


def materials(v, t, mats, uvs):
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    rng = np.random.default_rng(0)
    vals, wts, per, notes = {k: [] for k in ("Roughness", "Metallic", "Sheen Weight", "Sheen Roughness", "Specular IOR Level")}, [], {}, []
    for name in sorted(set(mats)):
        sel = np.flatnonzero(mats == name)
        frac = float(area[sel].sum() / max(area.sum(), 1e-12))
        m = bpy.data.materials.get(name)
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
        if b is None:
            per[name or "<none>"] = {"area_fraction": round(frac, 4), "error": "no Principled BSDF"}
            continue
        bc = rng.dirichlet((1, 1, 1), (len(sel), 4))
        uv = np.einsum("nsk,nkc->nsc", bc, uvs[sel]).reshape(-1, 2)
        rec = {"area_fraction": round(frac, 4), "base_color_textured": b.inputs["Base Color"].is_linked,
               "normal_linked": b.inputs["Normal"].is_linked, "roughness_textured": b.inputs["Roughness"].is_linked}
        wts.append(np.repeat(area[sel] / 4, 4))
        for k in vals:
            x = evaluate(b.inputs[k], uv)
            if x is None:
                notes.append(f"{name}: {k} is driven by nodes that cannot be evaluated")
                x = np.full(len(uv), np.nan)
            vals[k].append(x)
            rec[k.lower().replace(" ", "_") + "_median"] = None if np.isnan(x).all() else round(float(np.median(x)), 4)
        per[name] = rec
    good = [r for r in per.values() if "error" not in r]
    used = [r for r in per.values() if r["area_fraction"] >= 0.01]
    ok = bool(used) and all("error" not in r for r in used)
    out = {"materials": per, "notes": notes}

    def stat(k, q):
        if not good:
            return None
        x, w = np.concatenate(vals[k]), np.concatenate(wts)
        if np.isnan(x).any():
            return None
        o = np.argsort(x)
        return round(float(x[o][min(np.searchsorted(np.cumsum(w[o]) / w.sum(), q), len(x) - 1)]), 4)
    out.update(roughness_median=stat("Roughness", 0.5), roughness_p1=stat("Roughness", 0.01), roughness_p99=stat("Roughness", 0.99),
               metallic_max=stat("Metallic", 1.0), sheen_weight=stat("Sheen Weight", 0.5), sheen_roughness=stat("Sheen Roughness", 0.5),
               specular_ior_level=stat("Specular IOR Level", 0.5))
    out["pbr_channels"] = {"base_color": ok and all(r["base_color_textured"] for r in used), "normal": ok and all(r["normal_linked"] for r in used),
                           "roughness": ok and out["roughness_median"] is not None,
                           "sheen": ok and all((r["sheen_weight_median"] or 0) > 0 for r in used)}
    out["roughness_is_textured"] = ok and all(r["roughness_textured"] for r in used)
    return out


# --- side seam --------------------------------------------------------------------------------------------------------
def base_color_lab(sock, uv):
    """Lab of the base colour at UV samples: a constant or an image, without lighting. None if other nodes drive it."""
    if not sock.is_linked:
        return srgb_linear_to_lab(np.tile(np.array(sock.default_value[:3], float), (len(uv), 1)))
    n = sock.links[0].from_node
    if n.type != "TEX_IMAGE" or not n.image or not n.image.size[0]:
        return None
    rgb = np.stack([sample(n, uv, c) for c in range(3)], 1).astype(float)
    if n.image.colorspace_settings.name == "sRGB" and not n.image.is_float:  # byte images keep their encoded values
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return srgb_linear_to_lab(rgb)


def surface_samples(v, t, uvs, n=300_000):
    """Area-uniform points with UVs and triangle ids, so strips are filled whatever the triangle size."""
    rng = np.random.default_rng(0)
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    k = rng.choice(len(t), n, p=area / area.sum())
    b = rng.dirichlet((1, 1, 1), n)
    return np.einsum("nk,nkc->nc", b, v[t[k]]), np.einsum("nk,nkc->nc", b, uvs[k]), k


def side_seam(body, v, t, p, lab, bin_m=0.03, gap_m=0.003, strip_m=0.025):
    """Front against back colour at the left and right side seams.

    Per side and 30 mm height bin, the seam is the outermost X point of the outer trunk/leg cloth. The front strip is
    the cloth 3-25 mm in front of it, the back strip 3-25 mm behind. Sleeves are excluded: they would be the X extreme.
    """
    surf = body.surface
    dom = np.array(body.joint_names)[body.dom[surf[cKDTree(body.v[surf]).query(p)[1]]]]
    skip = np.array(["shoulder" in d or "arm" in d or "elbow" in d or "hand" in d or d in ("neck", "head") for d in body.joint_names])
    ok = ~np.isin(dom, np.array(body.joint_names)[skip])
    ok &= p[:, 2] < body.joints[body.joint_names.index("left_arm"), 2] - 0.08  # below the armpit
    out = {"side_seam_delta_e": None, "sides": {}}
    tree = BVHTree.FromPolygons(np.asarray(v, float).tolist(), np.asarray(t).tolist())
    for side, s in (("left", 1), ("right", -1)):
        q, L = p[ok & (p[:, 0] * s > 0)], lab[ok & (p[:, 0] * s > 0)]
        bins = np.floor(q[:, 2] / bin_m).astype(int)
        rows, strips = [], ([], [])
        for b in np.unique(bins):
            i = np.flatnonzero(bins == b)
            x = q[i, 0] * s
            seam_y = np.median(q[i[np.argsort(-x)[:max(5, len(i) // 200)]], 1])
            d = q[i, 1] - seam_y
            near = i[(np.abs(d) > gap_m) & (np.abs(d) < strip_m) & (x > x.max() - 0.03)]
            # Outer layer only: no other cloth within 20 mm further out.
            near = np.array([k for k in near if tree.ray_cast(Vector(q[k] + [s * 5e-4, 0, 0]), Vector((s, 0, 0)), 0.02)[0] is None], int)
            f, r = near[q[near, 1] < seam_y], near[q[near, 1] > seam_y]
            if len(f) < 10 or len(r) < 10:
                continue
            strips[0].append(L[f].mean(0)), strips[1].append(L[r].mean(0))
            rows.append(float(delta_e_2000(strips[0][-1], strips[1][-1])))
        if len(rows) < 3:
            out["sides"][side] = {"mean": None, "bins": len(rows)}
            continue
        F, R = np.mean(strips[0], 0), np.mean(strips[1], 0)
        out["sides"][side] = {"mean": round(float(np.mean(rows)), 3), "max_bin": round(max(rows), 3), "bins": len(rows),
                              "whole_strip": round(float(delta_e_2000(F, R)), 3), "front_lab": F.round(2).tolist(), "back_lab": R.round(2).tolist()}
    m = [d["mean"] for d in out["sides"].values()]
    if None not in m:
        out["side_seam_delta_e"] = max(m)
    out["definition"] = "CIEDE2000 of front vs back strip (3-25 mm from the seam), mean over 30 mm height bins, worse side; base colour without lighting"
    return out


def side_seam_of_asset(body, v, t, mats, uvs):
    p, uv, k = surface_samples(v, t, uvs)
    lab = np.full((len(p), 3), np.nan)
    for name in set(mats):
        m = bpy.data.materials.get(name)
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
        sel = mats[k] == name
        c = base_color_lab(b.inputs["Base Color"], uv[sel]) if b else None
        if c is None:
            return {"side_seam_delta_e": None, "error": f"{name}: base colour is not a plain image or constant; bake it first"}
        lab[sel] = c
    return side_seam(body, v, t, p, lab)


def glb_info(path):
    """Triangles and PBR channels read directly from the GLB header (no importer involved)."""
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<III", f.read(12))
        n, kind = struct.unpack("<II", f.read(8))
        if magic != 0x46546C67 or kind != 0x4E4F534A:
            raise SystemExit(f"not a GLB file: {path}")
        g = json.loads(f.read(n))
    tris, used, morph = 0, set(), []
    for node in g.get("nodes", []):  # instances count, unused meshes do not
        if "mesh" not in node:
            continue
        me = g["meshes"][node["mesh"]]
        morph += me.get("extras", {}).get("targetNames", [])
        for p in me["primitives"]:
            c = g["accessors"][p["indices"] if "indices" in p else p["attributes"]["POSITION"]]["count"]
            tris += {4: c // 3, 5: max(c - 2, 0), 6: max(c - 2, 0)}.get(p.get("mode", 4), 0)
            used.add(p.get("material"))
    ms = [g["materials"][i] if i is not None else {} for i in used]
    has = lambda f: bool(ms) and all(f(m) for m in ms)
    pbr = lambda m: m.get("pbrMetallicRoughness", {})
    return {"triangles": tris, "size_bytes": os.path.getsize(path), "morph_targets": sorted(set(morph)),
            "pbr_channels": {"base_color": has(lambda m: "baseColorTexture" in pbr(m)), "normal": has(lambda m: "normalTexture" in m),
                             "roughness": has(lambda m: "metallicRoughnessTexture" in pbr(m) or "roughnessFactor" in pbr(m)),
                             "sheen": has(lambda m: "KHR_materials_sheen" in m.get("extensions", {}))}}


# --- hygiene ----------------------------------------------------------------------------------------------------------
def temp_residuals(staging):
    files = [os.path.relpath(os.path.join(d, f), staging) for d, _, fs in os.walk(staging) for f in fs]
    return len(files), sorted(files)[:20]


def isolation(contract, home="/home/higgs", baseline=f"{gc.GB}/outputs/preflight_baseline.json", tmp_roots=("/tmp", "/var/tmp"),
              allowed=("gpu_garment.lock",)):
    """Forbidden caches, anything new in the home directory, changed dotfiles, own files in the system temp folders."""
    bad = [p for p in contract["quality_and_runtime_gates"]["forbidden_external_paths"] if os.path.lexists(p)]
    res = {"forbidden_paths_present": bad, "baseline_found": os.path.isfile(baseline)}
    if res["baseline_found"]:
        with open(baseline) as f:
            base = json.load(f)
        now = []
        for d, ds, fs in os.walk(home):
            if d == home:
                ds[:] = [x for x in ds if x != "garment-bench"]
            now += [os.path.relpath(os.path.join(d, x), home) for x in ds + fs]
        sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
        res["new_home_entries"] = sorted(set(now) - set(base["home_tree"]))
        res["changed_dotfiles"] = [f for f, h in base["sha256"].items() if sha(os.path.join(home, f)) != h]
        res["own_files_in_system_temp"] = [os.path.join(r, x) for r in tmp_roots if os.path.isdir(r) for x in sorted(os.listdir(r))
                                           if x not in allowed and x not in base["own_files_in_tmp"] + base["own_files_in_var_tmp"]
                                           and os.lstat(os.path.join(r, x)).st_uid == os.getuid()]
    clean = res["baseline_found"] and not any(res[k] for k in ("forbidden_paths_present", "new_home_entries", "changed_dotfiles",
                                                               "own_files_in_system_temp"))
    return clean, res


def license_tags(entries):
    out = []
    for e in entries:
        e = {"name": "?", "license": e} if isinstance(e, str) else dict(e)
        text = f"{e.get('name', '')} | {e.get('license', '')} | {e.get('notes', '')}"
        e["flags"] = (["NC"] if NC_RE.search(text) else []) + (["Korea-excluded"] if KR_RE.search(text) else []) + \
                     ([] if e.get("license") else ["license-missing"])
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", required=True)
    ap.add_argument("--web-glb", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--extra-metrics")
    ap.add_argument("--slot", choices=["top", "outer", "bottom", "skirt"], required=True)
    ap.add_argument("--fabric")
    ap.add_argument("--staging-dir", default=gc.STAGING_DIR)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    load = lambda p: json.load(open(p))
    contract, extra = load(a.contract), load(a.extra_metrics) if a.extra_metrics else {}
    gates = contract["quality_and_runtime_gates"]
    mask = (extra.get("body_mask") or {}).get("vertex_indices") or []
    bodies = {p: gc.BodyPreset(p) for p in ("base", gc.MAX_KEY)}

    web = glb_info(a.web_glb)
    clip, polys, pbr = {}, {}, None
    for label, path in (("web_glb", a.web_glb), ("blend", a.garment)):  # .blend last: its materials are inspected below
        obs = gc.open_garment(path)
        clip[label] = {}
        for preset, body in bodies.items():
            morph = gc.set_preset(obs, preset)
            v, t, mats, uvs = gc.garment_arrays(obs)
            if preset == "base":
                polys[label] = len(t)
                pbr = materials(v, t, mats, uvs)
                seam = side_seam_of_asset(body, v, t, mats, uvs)
            clip[label][preset] = {**clipping(body, v, t, mask), **({"max_shape_key_found": morph} if preset != "base" else {})}
    missing = [im.name for im in bpy.data.images if im.source == "FILE" and not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath))]

    def worst(preset):
        # A GLB without the max-body morph target cannot be judged on the max body; the .blend always is.
        c = [r[preset] for k, r in clip.items() if k == "blend" or r[preset].get("max_shape_key_found", True)]
        x = [r["clipping_pct"] for r in c]
        return None if None in x else max(x)
    residual, files = temp_residuals(a.staging_dir)
    clean, iso = isolation(contract)
    tags = license_tags(extra.get("licenses") or [])
    std = contract["pbr_fabric_standards"]["fabrics"].get(a.fabric or "")
    in_range = lambda x, r: None if x is None else bool(r[0] - 1e-3 <= x <= r[1] + 1e-3)
    m = {
        "slot": a.slot, "fabric": a.fabric,
        "peak_vram_gb": extra.get("peak_vram_gb"), "cold_start_sec": extra.get("cold_start_sec"), "warm_infer_sec": extra.get("warm_infer_sec"),
        "raw_poly_count": extra.get("raw_poly_count", polys["blend"]),
        "raw_poly_count_source": "extra_metrics" if "raw_poly_count" in extra else "fitted .blend with modifiers",
        "blend_poly_count": polys["blend"], "web_poly_count": web["triangles"], "web_under_25k": web["triangles"] <= gates["web_target_max_triangles"],
        "clipping_pct_base": worst("base"), "clipping_pct_max": worst(gc.MAX_KEY),
        "clipping_threshold_pct": gates["max_body_clipping_pct_base"], "clipping_detail": clip, "body_mask_vertices": len(mask),
        "temp_input_residuals": residual, "temp_input_residual_files": files, "temp_staging_dir": a.staging_dir,
        "pbr_channels": pbr["pbr_channels"], "roughness_median": pbr["roughness_median"], "metallic_max": pbr["metallic_max"],
        "sheen_weight": pbr["sheen_weight"], "pbr_detail": {k: v for k, v in pbr.items() if k != "pbr_channels"},
        "side_seam_delta_e": seam["side_seam_delta_e"], "side_seam_detail": {k: x for k, x in seam.items() if k != "side_seam_delta_e"},
        "web_glb": web, "missing_images": missing,
        "isolation_clean": clean, "isolation_detail": iso,
        "license_tags": tags, "license_flags": sorted({f for t in tags for f in t["flags"]}), "licenses_declared": bool(tags)}
    if std:
        m["fabric_range_check"] = {"roughness_median": in_range(m["roughness_median"], std["roughness_range"]),
                                   "metallic_max": in_range(m["metallic_max"], [0, std["metallic_max"]]),
                                   "sheen_weight": in_range(m["sheen_weight"], std["sheen_weight"]),
                                   "sheen_roughness": in_range(pbr["sheen_roughness"], std["sheen_roughness"]),
                                   "specular_ior_level": in_range(pbr["specular_ior_level"], std["specular_ior_level"])}
    with open(a.out_json, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: m[k] for k in ("clipping_pct_base", "clipping_pct_max", "web_poly_count", "roughness_median", "isolation_clean")}))


if __name__ == "__main__":
    main()
