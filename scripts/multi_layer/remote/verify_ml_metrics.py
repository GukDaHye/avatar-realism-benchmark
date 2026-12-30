#!/usr/bin/env python3
"""Measure one to three worn garment layers against specs/multi_layer/contract.json. CPU only, render-python. Never a verdict.

  verify_ml_metrics.py --style untucked|tucked_in --contract contract.json --out-json metrics.json
      [--top t.blend t.glb] [--bottom b.blend b.glb] [--jacket j.blend j.glb] [--occlusion-json occlusion_masks.json] [--extra-metrics x.json]

Files and layer pairs are measured in parallel processes (--stage is internal).

Inter-layer penetration: share of the inner layer's covered surface that lies on the wrong side of the outer layer. A sample is
fine when at least one way from it to the skin (nearest skin point, or along the cloth normal) is free of outer cloth; it
penetrates when every way crosses outer cloth. This needs no trusted normals and works for single sheets and solid cloth.
Triangles that really intersect are counted separately. Masked inner triangles are left out of the headline; the raw number
is always reported next to it.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_common as mc  # noqa: E402  (first: guard, then bpy)
import ml_hygiene as hy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from ml_common import gc, vm  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

COVER_M, REACH_M = 0.150, 0.250
RIM_ALLOWANCE_M = 0.040  # tucked-in only: a blouse may hang this far over the outside of the waistband
SAMPLES = 150_000


# --- layer against layer ----------------------------------------------------------------------------------------------
def tri_normals(v, t):
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def over_the_rim(p, bad, crossing, ov):
    """Penetrating samples that only hang over the top edge of the outer layer: near the rim and never cutting through it."""
    out = np.zeros(len(p), bool)
    i = np.flatnonzero(bad)
    if not len(i):
        return out
    c = ov[ov[:, 2] > np.quantile(ov[:, 2], 0.98)].mean(0)
    sector = lambda q: ((np.arctan2(q[:, 0] - c[0], q[:, 1] - c[1]) + np.pi) / (2 * np.pi) * 72).astype(int) % 72
    rim = np.full(72, -np.inf)
    np.maximum.at(rim, sector(ov), ov[:, 2])
    e = cKDTree(p[i]).query_pairs(0.008, output_type="ndarray")
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(i), len(i))), directed=False)[1]
    wrong = rim[sector(p[i])] - p[i, 2] > RIM_ALLOWANCE_M
    if len(crossing):
        wrong |= cKDTree(crossing).query(p[i])[0] < 0.008
    out[i] = ~np.isin(lab, lab[wrong])
    return out


def inter_layer(b, inner, outer, mask=None, rim_allowance=False, n=SAMPLES):
    """inner, outer: (vertices, triangles). mask: hidden inner triangles."""
    (v, t), (ov, ot) = inner, outer
    used, ot = np.unique(ot, return_inverse=True)  # loose vertices must not count as cloth, e.g. for the waistband rim
    ov, ot = ov[used], ot.reshape(-1, 3)
    p, _, k = vm.surface_samples(v, t, np.zeros((len(t), 3, 2)), n)
    N = tri_normals(v, t)[k]
    skin, O, I = mc.bvh(b.v, b.quads), mc.bvh(ov, ot), mc.bvh(v, t)
    # Beside the chest the nearest skin of a loose tee can be the arm, across the outer sleeve. Such a sample may also go to the nearest torso skin.
    limb = np.array([j.split("_")[1:2] in (["arm"], ["elbow"], ["hand"]) for j in b.joint_names])[b.dom[b.quads]].any(1)
    torso, by_torso = mc.bvh(b.v, b.quads[~limb]), np.zeros(n, bool)
    near_outer = ((p > ov.min(0) - COVER_M) & (p < ov.max(0) + COVER_M)).all(1)
    bad, cov, dist = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    for i in np.flatnonzero(near_outer):
        q, m = Vector(p[i]), Vector(N[i])
        s, _, face, d = skin.find_nearest(q)
        ways = [((s - q) / d, d)] if d > 1e-6 else []
        hits = sorted((h, sg) for h, sg in ((skin.ray_cast(q + m * sg * 1e-5, m * sg, REACH_M)[3], sg) for sg in (1, -1)) if h is not None)
        if len(hits) == 2 and hits[0][0] < 0.5 * hits[1][0]:
            hits = hits[:1]  # clearly this side; between two body parts of similar distance both ways count
        ways += [(m * sg, h) for h, sg in hits]
        free = next((u for u, h in ways if O.ray_cast(q + u * 1e-5, u, h)[0] is None), None)
        if free is None and ways and limb[face]:
            s, _, _, d = torso.find_nearest(q)
            u = (s - q) / max(d, 1e-9)
            if d < REACH_M and O.ray_cast(q + u * 1e-5, u, d)[0] is None:
                free, by_torso[i] = u, True
        if free is None and ways:
            bad[i] = True
        elif free is not None:
            lim = skin.ray_cast(q, -free, COVER_M)[3] or COVER_M
            cov[i] = O.ray_cast(q, -free, lim)[0] is not None
        if bad[i] or cov[i]:
            dist[i] = O.find_nearest(q)[3]
    cut = np.unique([j for _, j in O.overlap(I)]).astype(int)
    rim = over_the_rim(p, bad, v[t[cut]].mean(1), ov) if rim_allowance else np.zeros(n, bool)
    hidden = mask if mask is not None else np.zeros(len(t), bool)
    vis = ~hidden[k]
    pct = lambda sel, vs: round(100 * float((sel & vs).sum()) / max(int(((bad | cov) & vs).sum()), 1), 4)
    hard, every = bad & ~rim, np.ones(n, bool)
    return {"penetration_pct": pct(hard, vis), "penetration_pct_raw_unmasked": pct(hard, every), "over_waistband_rim_pct": pct(rim, vis),
            "penetration_pct_including_over_rim": pct(bad, vis), "penetration_pct_without_torso_way": pct(hard | by_torso, vis), "penetration_pct_raw_without_torso_way": pct(hard | by_torso, every),
            "covered_samples": int(((bad | cov) & vis).sum()), "covered_samples_raw": int((bad | cov).sum()),
            "penetrating_samples": int((hard & vis).sum()), "penetrating_samples_raw": int(hard.sum()),
            "max_depth_mm": round(1000 * float(dist[hard & vis].max()), 2) if (hard & vis).any() else 0.0,
            "intersecting_triangles": int((~hidden[cut]).sum()), "intersecting_triangles_raw": len(cut),
            "gap_mm_p1_p50": [round(1000 * float(x), 2) for x in np.nanquantile(dist[cov & vis], [0.01, 0.5])] if (cov & vis).any() else None,
            "masked_inner_triangles": int(hidden.sum()), "penetrating_centre": p[hard & vis].mean(0).round(3).tolist() if (hard & vis).any() else None}


# --- layer against body -----------------------------------------------------------------------------------------------
def airgap(b, lm, v, t, layer, n=40_000):
    """Distance from the inner face of this layer to the nearest skin, in mm. A lower bound of the horizontal gap."""
    p, _, k = vm.surface_samples(v, t, np.zeros((len(t), 3, 2)), n)
    skin, cloth = mc.bvh(b.v, b.quads), mc.bvh(v, t)
    dist, arm = np.full(len(p), np.nan), np.zeros(len(p), int)
    side = np.array([1 if x in ("left_arm", "left_elbow") else -1 if x in ("right_arm", "right_elbow") else 0 for x in b.joint_names])
    for i, q in enumerate(p):
        q = Vector(q)
        loc, nrm, f, d = skin.find_nearest(q)
        if d > 1e-4:
            u = (loc - q) / d
            if cloth.ray_cast(q + u * 5e-5, u, d - 1e-4)[0] is not None:
                continue  # an outer face: other cloth of this layer lies between it and the skin
        dist[i] = d if (q - loc).dot(nrm) >= 0 else -d
        arm[i] = side[b.dom[b.quads[f][0]]]
    ok, mm = ~np.isnan(dist), dist * 1000
    ring = lambda r: lm["rings"][r]["center"]
    x, y, z = p.T
    at = lambda r, w=0.04: abs(z - ring(r)[2]) < w
    torso = ok & (arm == 0)
    lo, hi = np.quantile(z[torso], [0.0005, 0.9995])
    if layer == "bottom":
        zones = {"waistband": torso & (z > hi - 0.03), "hip": torso & at("hip_contract_z"), "thigh": torso & at("thigh_left"), "knee": torso & at("knee_left"), "hem": torso & (z < lo + 0.025)}
    else:
        yb, yw = ring("bust")[1], ring("waist")[1]
        cuff = np.zeros(len(p), bool)
        for s, name in ((1, "left"), (-1, "right")):
            a, e = (np.array(lm["joints"][f"{name}_{j}"]) for j in ("arm", "elbow"))
            ax, sel = (p - a) @ (e - a) / ((e - a) @ (e - a)), ok & (arm == s)
            if sel.sum() > 50:
                cuff |= sel & (ax > np.quantile(ax[sel], 0.995) - 0.025 / np.linalg.norm(e - a))
        zones = {"chest": torso & at("bust") & (y < yb - 0.02) & (abs(x) < 0.16), "waist": torso & at("waist"),
                 "back": torso & (z > ring("waist")[2]) & (z < ring("bust")[2]) & (y > (yb + yw) / 2 + 0.02) & (abs(x) < 0.12), "sleeve_cuff": cuff, "hem": torso & (z < lo + 0.025)}
    q = lambda m, r: round(float(np.quantile(mm[m], r)), 2) if m.sum() >= 20 else None
    return {**{f"{name}_p50": q(m, 0.5) for name, m in zones.items()}, "all_p50": q(ok, 0.5), "min_clearance_mm": round(float(np.nanmin(mm)), 2),
            "cloth_samples_inside_body_pct": round(100 * float((mm[ok] < 0).mean()), 4), "detail": {name: {"p10": q(m, 0.1), "p90": q(m, 0.9), "samples": int(m.sum())} for name, m in zones.items()}}


def body_penetration(b, v, t, mask):
    raw = vm.clipping(b, v, t)
    seen = vm.clipping(b, v, t[~mask]) if mask is not None and mask.any() and not mask.all() else raw
    return {"penetration_pct": seen["clipping_pct"], "penetration_pct_raw_unmasked": raw["clipping_pct"], "visible": seen, "raw": raw if seen is not raw else "same as visible"}


def colour(mats, v, t, uvs):
    p, uv, k = vm.surface_samples(v, t, uvs, 300_000)
    rgb, _ = mc.base_color(mats, k, uv)
    if rgb is None:
        return {"error": "base colour is not a plain image or constant; bake it first"}
    m = rgb.max(1)
    return {"albedo_srgb_max": round(float(m.max()), 4), "albedo_srgb_p99_9": round(float(np.quantile(m, 0.999)), 4), "albedo_srgb_p50": round(float(np.median(m)), 4)}


# --- files ------------------------------------------------------------------------------------------------------------
def web_info(path):
    g, blob = mc.glb_json(path)
    sizes = []
    for im in g.get("images", []):
        if "bufferView" not in im:
            sizes.append({"name": im.get("name"), "external": im.get("uri", "")[:80]})
            continue
        bv = g["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        with Image.open(io.BytesIO(blob[o:o + bv["byteLength"]])) as p:
            sizes.append({"name": im.get("name"), "size": list(p.size), "mime": im.get("mimeType"), "bytes": bv["byteLength"]})
    info, ms = vm.glb_info(path), g.get("materials", [])
    info["pbr_channels"]["ao"] = bool(ms) and all("occlusionTexture" in m for m in ms)
    base = {g["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]].get("source") for m in ms if "baseColorTexture" in m.get("pbrMetallicRoughness", {})}
    sheen = [m.get("extensions", {}).get("KHR_materials_sheen", {}).get("sheenColorFactor") for m in ms]
    return {**info, "glb_size_mb": round(os.path.getsize(path) / 1e6, 3), "draco_compressed": mc.is_draco(path), "images": sizes,
            "embedded_tex_max_px": max((max(s["size"]) for s in sizes if "size" in s), default=0),
            "base_color_px": min((max(sizes[i]["size"]) for i in base if i is not None and "size" in sizes[i]), default=0),
            "all_images_embedded": all("size" in s for s in sizes), "double_sided": bool(ms) and all(m.get("doubleSided") for m in ms),
            # Read from the file: Blender's exporter drops the sheen weight and its importer cannot show that.
            "sheen_weight": round(max(max(s) if s else 0.0 for s in sheen), 4) if sheen else None, "extensions_used": g.get("extensionsUsed", [])}


def image_exposure(render, mask):
    """Clipped-white share and tonal spread of the masked pixels of one picture (8-bit RGB, boolean mask)."""
    if mask.sum() < 100:
        return {"garment_px": int(mask.sum()), "clipped_white_pct": None}
    px = render[mask]
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    return {"garment_px": int(mask.sum()), "clipped_white_pct": round(100 * float((px.min(1) >= 250).mean()), 4),
            "luma_p5_p50_p95": np.percentile(lum, [5, 50, 95]).round(1).tolist(), "luma_max": round(float(lum.max()), 1)}


def layer_pixels(id_image, layer):
    """Boolean mask of one layer in an id picture (top red, bottom green, jacket blue, everything else black)."""
    c = mc.LAYERS.index(layer)
    return (id_image[..., c] > 200) & (np.delete(id_image, c, 2).max(2) < 60)


# --- stages: one process each -----------------------------------------------------------------------------------------
def stage_layer(job):
    path, layer = job["path"], job["layer"]
    obs = mc.open_layer(path)
    v, t, mats, uvs = gc.garment_arrays(obs)
    present, occ = [x for x in job["present"] if x != layer], json.load(open(job["occ"])) if job["occ"] else None
    mask = mc.web_mask(occ, layer, present, path, uvs) if path.endswith(".glb") else mc.blend_mask(occ, layer, present, obs)
    np.savez(job["npz"], v=v, t=t, mask=mask if mask is not None else np.zeros(len(t), bool))
    b, lm = mc.body(), mc.landmarks()
    return {"triangles": len(t), "masked_triangles": int(mask.sum()) if mask is not None else 0, "body": body_penetration(b, v, t, mask), "colour": colour(mats, v, t, uvs),
            "pbr": vm.materials(v, t, mats, uvs), "airgap": airgap(b, lm, v, t, layer),
            "missing_images": [im.name for im in mc.bpy.data.images if im.source == "FILE" and not im.packed_file and not os.path.exists(mc.bpy.path.abspath(im.filepath))]}


def stage_pair(job):
    i, o = np.load(job["inner_npz"]), np.load(job["outer_npz"])
    return {"inner": job["inner"], "outer": job["outer"], **inter_layer(mc.body(), (i["v"].astype(float), i["t"]), (o["v"].astype(float), o["t"]), i["mask"], job["rim_allowance"])}


def run_jobs(jobs, folder):
    """{key: job} -> {key: result}, every job in its own process."""
    ps = {}
    for key, job in jobs.items():
        f = os.path.join(folder, key)
        with open(f + ".job.json", "w") as fh:
            json.dump(job, fh)
        ps[key] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--stage", f + ".job.json", f + ".out.json"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = {}
    for key, p in ps.items():
        log = p.communicate()[0]
        if p.returncode:
            raise SystemExit(f"stage {key} failed:\n{log[-3000:]}")
        out[key] = json.load(open(os.path.join(folder, key) + ".out.json"))
    return out


def threshold_checks(m, c):
    """Number against contract, item by item. Information for the Orchestrator, not a verdict."""
    g = c["pre_gate_thresholds"]
    lt, le = lambda x, y: None if x is None else bool(x < y), lambda x, y: None if x is None else bool(x <= y + 1e-9)
    rng = lambda x, r: None if x is None else bool(r[0] - 1e-3 <= x <= r[1] + 1e-3)
    out = {"body_garment_penetration": lt(m["body_garment_penetration_pct"]["worst"], g["body_garment_penetration_pct_max"]),
           "inter_layer_penetration": lt(m["inter_layer_penetration_pct"]["worst"], g["inter_layer_penetration_pct_max"]) if m["inter_layer_penetration_pct"]["pairs"] else None,
           "albedo_white": le(m["albedo_white_srgb_max"], g["white_tee_albedo_srgb_max"]), "rendered_clipped_white": le(m.get("rendered_clipped_white_pct"), g["rendered_clipped_white_pct_max"]),
           "temp_input_residuals": m["temp_input_residuals"] == g["temp_input_residuals_allowed"], "isolation_clean": m["isolation_clean"], "license_audit_pass": m["license_audit_pass"],
           "residual_vram_own": None if m.get("residual_vram_own_mib") is None else m["residual_vram_own_mib"] == 0}
    for k, x in m["layers"].items():
        s = c["garments"][k]
        out[k] = {"roughness_median": rng(x["roughness_median"], s["roughness_range"]), "sheen_weight": rng(x["sheen_weight"], s["sheen_weight_range"]), "sheen_weight_web": rng(x["sheen_weight_web"], s["sheen_weight_range"]),
                  "metallic_max": le(x["metallic_max"], s["metallic_max"]), "web_poly_count": le(x["web_poly_count"], g["per_layer_web_triangles_max"]), "glb_size": le(x["glb_size_mb"], g["per_layer_draco_glb_max_mb"]),
                  "base_color_px": x["base_color_px"] >= g["base_color_resolution_min"], "draco_compressed": x["draco_compressed"], "pbr_channels": all(x["pbr_channels"].values())}
    return out


def main():
    if sys.argv[1:2] == ["--stage"]:
        job = json.load(open(sys.argv[2]))
        r = (stage_layer if job["kind"] == "layer" else stage_pair)(job)
        json.dump(r, open(sys.argv[3], "w"))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in mc.LAYERS:
        ap.add_argument(f"--{k}", nargs=2, metavar=("BLEND", "GLB"))
    ap.add_argument("--style", required=True, choices=mc.STYLES)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--occlusion-json")
    ap.add_argument("--extra-metrics")
    ap.add_argument("--staging-dir", default=mc.STAGING_DIR)
    a = ap.parse_args()
    load = lambda p: json.load(open(p))
    c, extra = load(a.contract), load(a.extra_metrics) if a.extra_metrics else {}
    files = {k: getattr(a, k) for k in mc.LAYERS if getattr(a, k)}
    if not files:
        ap.error("at least one layer is required")
    present, kinds, P = list(files), {"dense": 0, "web": 1}, mc.pairs(files, a.style)
    with tempfile.TemporaryDirectory() as d:
        npz = lambda k, kind: os.path.join(d, f"{k}_{kind}.npz")
        L = run_jobs({f"{k}_{kind}": {"kind": "layer", "layer": k, "path": files[k][i], "npz": npz(k, kind), "present": present, "occ": a.occlusion_json and os.path.abspath(a.occlusion_json)}
                      for k in present for kind, i in kinds.items()}, d)
        X = run_jobs({f"{n}_{kind}": {"kind": "pair", "inner": i, "outer": o, "inner_npz": npz(i, kind), "outer_npz": npz(o, kind), "rim_allowance": n == "top_vs_bottom" and a.style == "tucked_in"}
                      for n, i, o in P for kind in kinds}, d)
    worst = lambda xs: None if not (xs := list(xs)) or None in xs else max(xs)
    web = {k: web_info(files[k][1]) for k in present}
    layers = {}
    for k in present:
        D, W = L[f"{k}_dense"], L[f"{k}_web"]
        get = lambda q: worst([D["colour"].get(q), W["colour"].get(q)])
        layers[k] = {"body_penetration_pct_dense": D["body"]["penetration_pct"], "body_penetration_pct_web": W["body"]["penetration_pct"],
                     "body_penetration_pct_raw_dense": D["body"]["penetration_pct_raw_unmasked"], "body_penetration_pct_raw_web": W["body"]["penetration_pct_raw_unmasked"],
                     "airgap_ease_mm": D["airgap"], "albedo_srgb_max": get("albedo_srgb_max"), "roughness_median": D["pbr"]["roughness_median"], "sheen_weight": D["pbr"]["sheen_weight"],
                     "sheen_weight_web": web[k]["sheen_weight"], "metallic_max": D["pbr"]["metallic_max"], "pbr_channels": {**D["pbr"]["pbr_channels"], "ao_web": web[k]["pbr_channels"]["ao"]},
                     "blend_poly_count": D["triangles"], "web_poly_count": web[k]["triangles"], "masked_triangles_dense": D["masked_triangles"], "masked_triangles_web": W["masked_triangles"],
                     "glb_size_mb": web[k]["glb_size_mb"], "draco_compressed": web[k]["draco_compressed"], "embedded_tex_max_px": web[k]["embedded_tex_max_px"], "base_color_px": web[k]["base_color_px"],
                     "missing_images": D["missing_images"], "web_glb": web[k], "detail": {"dense": D, "web": W}}
    pr = {n: {"inner": i, "outer": o, **{kind: X[f"{n}_{kind}"] for kind in kinds}} for n, i, o in P}
    for x in pr.values():
        x["worst_pct"], x["worst_pct_raw_unmasked"] = (max(x[kind][q] for kind in kinds) for q in ("penetration_pct", "penetration_pct_raw_unmasked"))
    residual, left = vm.temp_residuals(a.staging_dir)
    clean, iso = hy.isolation(c["remote_isolation"]["foreign_ignored_patterns"])
    lic, audit = hy.license_audit(c["license_policy"], extra.get("licenses") or [], sorted({*sys.modules, *extra.get("loaded_modules", [])}), tags=vm.license_tags)
    m = {"style": a.style, "layers_present": present, "occlusion_mask_active": any(x["masked_triangles_web"] or x["masked_triangles_dense"] for x in layers.values()),
         "body_garment_penetration_pct": {"worst": worst(x[q] for x in layers.values() for q in ("body_penetration_pct_dense", "body_penetration_pct_web")),
                                          **{k: {"dense": x["body_penetration_pct_dense"], "web": x["body_penetration_pct_web"]} for k, x in layers.items()}},
         "inter_layer_penetration_pct": {"worst": worst(x["worst_pct"] for x in pr.values()), "worst_raw_unmasked": worst(x["worst_pct_raw_unmasked"] for x in pr.values()), "pairs": pr},
         "albedo_white_srgb_max": layers.get("top", {}).get("albedo_srgb_max"), "layers": layers,
         **{k: extra.get(k) for k in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "cold_start_sec", "warm_infer_sec")},
         "temp_input_residuals": residual, "temp_input_residual_files": left, "isolation_clean": clean, "isolation_detail": iso, "license_audit_pass": lic, "license_audit": audit,
         "missing_images": sum((x["missing_images"] for x in layers.values()), [])}
    with open(a.out_json, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(json.dumps({"body": m["body_garment_penetration_pct"], "inter": {n: [x["worst_pct"], x["worst_pct_raw_unmasked"]] for n, x in pr.items()}, "isolation_clean": clean, "license_audit_pass": lic}))


if __name__ == "__main__":
    main()
