#!/usr/bin/env python3
"""Measure a fitted white tee against specs/overfit_tee/contract.json. CPU only, render-python. Never a verdict.

  verify_tee_metrics.py --garment tee.blend --web-glb tee.glb --contract contract.json --out-json metrics.json [--extra-metrics x.json]
"""
import argparse
import fnmatch
import hashlib
import io
import json
import os
import sys

import bpy
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tee_common as tc  # noqa: E402
from tee_common import gc, vm  # noqa: E402
from mathutils import Vector  # noqa: E402

INK_L = 60.0      # L* below this is dark ink (contract definition)
GHOST_DL = 6.0    # softer: this much darker than the fabric median, to see faint ghosting
SAMPLES = 400_000


# --- air gap ----------------------------------------------------------------------------------------------------------
def airgap(b, lm, v, t, n=60_000):
    """Distance from the inner cloth layer to the nearest skin, in mm. A lower bound of the horizontal gap."""
    p, _, k = vm.surface_samples(v, t, np.zeros((len(t), 3, 2)), n)
    skin, cloth = tc.bvh(b.v, b.quads), tc.bvh(v, t)
    dist, arm = np.full(len(p), np.nan), np.zeros(len(p), int)
    arm_joint = np.array([1 if n in ("left_arm", "left_elbow") else -1 if n in ("right_arm", "right_elbow") else 0 for n in b.joint_names])
    for i, q in enumerate(p):
        q = Vector(q)
        loc, nrm, f, d = skin.find_nearest(q)
        if d > 1e-4:
            u = (loc - q) / d
            if cloth.ray_cast(q + u * 5e-5, u, d - 1e-4)[0] is not None:
                continue  # an outer layer: other cloth lies between it and the skin
        dist[i] = d if (q - loc).dot(nrm) >= 0 else -d
        arm[i] = arm_joint[b.dom[b.quads[f][0]]]
    ok, mm = ~np.isnan(dist), dist * 1000
    zb, zw = (lm["rings"][r]["center"][2] for r in ("bust", "waist"))
    yb, yw = (lm["rings"][r]["center"][1] for r in ("bust", "waist"))
    x, y, z = p.T
    torso = ok & (arm == 0)
    zones = {"chest": torso & (abs(z - zb) < 0.04) & (y < yb - 0.02) & (abs(x) < 0.12),
             "waist": torso & (abs(z - zw) < 0.04),
             "back": torso & (z > zw) & (z < zb) & (y > (yb + yw) / 2 + 0.02) & (abs(x) < 0.12)}
    cuff = np.zeros(len(p), bool)
    for s, side in ((1, "left"), (-1, "right")):
        a, e = (np.array(lm["joints"][f"{side}_{j}"]) for j in ("arm", "elbow"))
        ax, sel = (p - a) @ (e - a) / ((e - a) @ (e - a)), ok & (arm == s)
        if sel.sum() > 50:
            cuff |= sel & (ax > np.quantile(ax[sel], 0.995) - 0.025 / np.linalg.norm(e - a))
    zones["sleeve_cuff"] = cuff
    q = lambda m, r: round(float(np.quantile(mm[m], r)), 2) if m.sum() >= 20 else None
    out = {f"{name}_p50": q(m, 0.5) for name, m in zones.items()}
    out["min_clearance_mm"] = round(float(np.nanmin(mm)), 2)
    out["detail"] = {name: {"p10": q(m, 0.1), "p90": q(m, 0.9), "samples": int(m.sum())} for name, m in zones.items()}
    out["cloth_samples_inside_body_pct"] = round(100 * float((mm[ok] < 0).mean()), 4)
    out["definition"] = "inner cloth layer to nearest skin; chest = front at bust height, waist = all round, back = waist to bust height, cuff = last 25 mm of each sleeve"
    return out


# --- colour -----------------------------------------------------------------------------------------------------------
def colour_metrics(b, v, t, mats, uvs):
    p, uv, k = vm.surface_samples(v, t, uvs, SAMPLES)
    rgb, lab = tc.base_color(mats, k, uv)
    if rgb is None:
        return {"error": "base colour is not a plain image or constant; bake it first"}
    skin = tc.bvh(b.v, b.quads)
    back = tc.visible_from((0, 1, 0), v, t, p, k, skin)
    return {"albedo_white_srgb_max": round(float(rgb.max()), 4), "albedo_white_srgb_p99_9": round(float(np.quantile(rgb.max(1), 0.999)), 4), "albedo_white_srgb_p50": round(float(np.median(rgb.max(1))), 4),
            **back_ink(lab, back)}


def back_ink(lab, back):
    """Share of the visible back panel that is dark ink. The fabric reference is the whole garment's median L*."""
    if back.sum() < 500:
        return {"mode1_back_dark_ink_bleed_pct": None, "back_samples": int(back.sum())}
    L, ref = lab[back, 0], float(np.median(lab[:, 0]))
    return {"mode1_back_dark_ink_bleed_pct": round(100 * float((L < INK_L).mean()), 4),
            "back_ghosting_pct": round(100 * float((L < ref - GHOST_DL).mean()), 4),
            "fabric_median_L": round(ref, 2), "back_min_L": round(float(L.min()), 2), "back_samples": int(back.sum())}


def image_exposure(render, mask):
    """Clipped-white share and tonal spread of the garment pixels of one picture (8-bit RGB arrays, mask = white garment)."""
    m = mask.min(2) > 200
    if m.sum() < 100:
        return {"garment_px": int(m.sum()), "clipped_white_pct": None}
    px = render[m]
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    q = np.percentile(lum, [5, 50, 95]).round(1).tolist()
    return {"garment_px": int(m.sum()), "clipped_white_pct": round(100 * float((px.min(1) >= 250).mean()), 4),
            "luma_p5_p50_p95": q, "luma_max": round(float(lum.max()), 1)}


# --- web file ---------------------------------------------------------------------------------------------------------
def web_info(path):
    g, blob = tc.glb_json(path)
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
    return {**info, "glb_size_mb": round(os.path.getsize(path) / 1e6, 3), "draco_compressed": tc.is_draco(path), "images": sizes,
            "embedded_tex_max_px": max((max(s["size"]) for s in sizes if "size" in s), default=0),
            "all_images_embedded": all("size" in s for s in sizes), "double_sided": bool(ms) and all(m.get("doubleSided") for m in ms),
            "sheen_color_factor": [m.get("extensions", {}).get("KHR_materials_sheen", {}).get("sheenColorFactor") for m in ms],
            "extensions_used": g.get("extensionsUsed", [])}


# --- hygiene ----------------------------------------------------------------------------------------------------------
FOREIGN = ("hair-bench*", "gpu_hair*", "hair_bench*", "turntable-vton-bench*", "gpu_turntable*", "gpu_vton*", "turntable_vton*")  # concurrent live projects: never ours, never judged


def isolation(home="/home/higgs", own="garment-tee-bench", baseline=f"{tc.GB}/outputs/preflight_baseline.json", tmp_roots=("/tmp", "/var/tmp"),
              allowed=("gpu_tee.lock",), foreign=FOREIGN):
    """New home entries, changed dotfiles and own files in the system temp folders since the baseline."""
    skip = lambda n: any(fnmatch.fnmatch(n, f) for f in foreign)
    res = {"baseline_found": os.path.isfile(baseline), "ignored_foreign_patterns": list(foreign)}
    if not res["baseline_found"]:
        return False, res
    with open(baseline) as f:
        base = json.load(f)
    now = []
    for d, ds, fs in os.walk(home):
        if d == home:
            ds[:] = [x for x in ds if x != own and not skip(x)]
        now += [os.path.relpath(os.path.join(d, x), home) for x in ds + fs]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
    res["new_home_entries"] = sorted(set(now) - set(base["home_tree"]))
    res["changed_dotfiles"] = [f for f, h in base["sha256"].items() if sha(os.path.join(home, f)) != h]
    known, stray = {*base["own_files_in_tmp"], *base["own_files_in_var_tmp"], *allowed}, []
    for r in tmp_roots:
        for x in sorted(os.listdir(r)) if os.path.isdir(r) else []:
            try:
                if x not in known and not skip(x) and os.lstat(os.path.join(r, x)).st_uid == os.getuid():
                    stray.append(os.path.join(r, x))
            except FileNotFoundError:  # a live foreign job may delete its files while we look
                pass
    res["own_files_in_system_temp"] = stray
    return not any(res[k] for k in ("new_home_entries", "changed_dotfiles", "own_files_in_system_temp")), res


def license_audit(policy, extra, root=tc.GB):
    """Banned packages in the environments, the weight cache, the declared licences and the modules a job loaded."""
    tokens = {b: tc.norm_name(b.split("/")[-1]) for b in policy["banned_packages_and_weights"]}
    hit = lambda s: [b for b, k in tokens.items() if k in tc.norm_name(s)]
    found = []
    for d, ds, fs in os.walk(os.path.join(root, "envs")):
        found += [{"banned": b, "where": os.path.join(d, x)} for x in ds + fs for b in hit(x)]
        ds[:] = [x for x in ds if not hit(x) and x != "__pycache__"]
    hub = os.path.join(root, "cache", "hf", "hub")
    found += [{"banned": b, "where": os.path.join(hub, x)} for x in (os.listdir(hub) if os.path.isdir(hub) else []) for b in hit(x)]
    found += [{"banned": b, "where": f"loaded module {x}"} for x in extra.get("loaded_modules", []) for b in hit(x)]
    tags = vm.license_tags(extra.get("licenses") or [])
    found += [{"banned": b, "where": f"declared: {e.get('name')}"} for e in tags for b in hit(str(e.get("name", "")))]
    flags = sorted({f for e in tags for f in e["flags"]})
    other = [f"{e['name']}: {e.get('license')}" for e in tags if e.get("license") not in policy["allowed_runtime_licenses"] and e.get("role") != "verification_only"]
    return not found and not flags and not other, {"banned_found": found[:50], "license_flags": flags, "runtime_licenses_not_on_allow_list": other,
                                                   "licenses": tags, "licenses_declared": bool(tags)}


def threshold_checks(m, c):
    """Number against contract, item by item. Information for the Orchestrator, not a verdict."""
    g, s, t = c["pre_gate_thresholds"], c["pbr_cotton_jersey_spec"], c["garment"]["silhouette_targets"]
    lt = lambda x, y: None if x is None else bool(x < y)
    le = lambda x, y: None if x is None else bool(x <= y + 1e-9)
    ge = lambda x, y: None if x is None else bool(x >= y)
    rng = lambda x, r: None if x is None else bool(r[0] - 1e-3 <= x <= r[1] + 1e-3)
    a = m["airgap_ease_mm"]
    return {"clipping_pct_dense": lt(m["clipping_pct_dense"], g["static_clipping_pct_max"]), "clipping_pct_web": lt(m["clipping_pct_web"], g["static_clipping_pct_max"]),
            "chest_airgap": ge(a["chest_p50"], t["chest_airgap_ease_mm_min"]), "waist_airgap": ge(a["waist_p50"], t["waist_airgap_ease_mm_min"]),
            "back_airgap": ge(a["back_p50"], t["back_airgap_ease_mm_min"]), "sleeve_cuff_airgap": ge(a["sleeve_cuff_p50"], t["sleeve_cuff_airgap_ease_mm_min"]),
            "albedo_white": le(m["albedo_white_srgb_max"], s["anti_blowout_white_albedo_srgb_max"]),
            "rendered_clipped_white": le(m.get("rendered_clipped_white_pct"), s["rendered_clipped_white_pct_max"]),
            "roughness_median": rng(m["roughness_median"], s["roughness_range"]), "sheen_weight": rng(m["sheen_weight"], s["sheen_weight_range"]), "sheen_weight_web": rng(m["sheen_weight_web"], s["sheen_weight_range"]),
            "metallic_max": le(m["metallic_max"], s["metallic_max"]), "side_seam_delta_e": le(m["side_seam_delta_e"], g["side_seam_delta_e_max"]),
            "back_ink_bleed": le(m["mode1_back_dark_ink_bleed_pct"], g["mode1_back_dark_ink_bleed_pct_max"]),
            "web_poly_count": le(m["web_poly_count"], g["web_target_max_triangles"]), "glb_size_hard_max": le(m["glb_size_mb"], g["standalone_glb_hard_max_mb"]),
            "draco_compressed": m["draco_compressed"], "embedded_tex_px": ge(m["embedded_tex_max_px"], s["base_color_resolution_min"]),
            "temp_input_residuals": m["temp_input_residuals"] == 0, "isolation_clean": m["isolation_clean"], "license_audit_pass": m["license_audit_pass"]}


def measure(path, b, lm, full):
    obs = tc.open_tee(path)
    v, t, mats, uvs = gc.garment_arrays(obs)
    r = {"triangles": len(t), "clipping": vm.clipping(b, v, t), "colour": colour_metrics(b, v, t, mats, uvs),
         "seam": vm.side_seam_of_asset(b, v, t, mats, uvs), "pbr": vm.materials(v, t, mats, uvs)}
    if full:
        r["airgap"] = airgap(b, lm, v, t)
        r["missing_images"] = [im.name for im in bpy.data.images if im.source == "FILE" and not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath))]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("garment", "web-glb", "contract", "out-json"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--extra-metrics")
    ap.add_argument("--staging-dir", default=tc.STAGING_DIR)
    a = ap.parse_args()
    load = lambda p: json.load(open(p))
    c, extra = load(a.contract), load(a.extra_metrics) if a.extra_metrics else {}
    b, lm = tc.body(), tc.landmarks()
    web = web_info(a.web_glb)
    W, D = measure(a.web_glb, b, lm, False), measure(a.garment, b, lm, True)
    worst = lambda *x: None if None in x else max(x)
    residual, files = vm.temp_residuals(a.staging_dir)
    clean, iso = isolation()
    lic, audit = license_audit(c["license_policy"], extra)
    # Web sheen is read from the file: Blender's exporter drops the weight, its importer cannot show that.
    sheen = [max(x) if x else 0.0 for x in web["sheen_color_factor"]]
    get = lambda k: worst(D["colour"].get(k), W["colour"].get(k))
    m = {"clipping_pct_dense": D["clipping"]["clipping_pct"], "clipping_pct_web": W["clipping"]["clipping_pct"],
         "airgap_ease_mm": D["airgap"], "albedo_white_srgb_max": get("albedo_white_srgb_max"),
         "roughness_median": D["pbr"]["roughness_median"], "sheen_weight": D["pbr"]["sheen_weight"], "sheen_weight_web": round(max(sheen), 4) if sheen else None, "metallic_max": D["pbr"]["metallic_max"],
         "specular_ior_level": D["pbr"]["specular_ior_level"], "sheen_roughness": D["pbr"]["sheen_roughness"],
         "side_seam_delta_e": worst(D["seam"]["side_seam_delta_e"], W["seam"]["side_seam_delta_e"]),
         "mode1_back_dark_ink_bleed_pct": get("mode1_back_dark_ink_bleed_pct"), "back_ghosting_pct": get("back_ghosting_pct"),
         "pbr_channels": {**D["pbr"]["pbr_channels"], "ao_web": web["pbr_channels"]["ao"]},
         "raw_poly_count": extra.get("raw_poly_count", D["triangles"]), "blend_poly_count": D["triangles"], "web_poly_count": web["triangles"],
         "glb_size_mb": web["glb_size_mb"], "draco_compressed": web["draco_compressed"], "embedded_tex_max_px": web["embedded_tex_max_px"],
         "peak_vram_own_gb": extra.get("peak_vram_own_gb"), "peak_vram_gpu_gb": extra.get("peak_vram_gpu_gb"), "residual_vram_own_mib": extra.get("residual_vram_own_mib"),
         "cold_start_sec": extra.get("cold_start_sec"), "warm_infer_sec": extra.get("warm_infer_sec"),
         "temp_input_residuals": residual, "temp_input_residual_files": files, "isolation_clean": clean, "isolation_detail": iso,
         "license_audit_pass": lic, "license_audit": audit, "missing_images": D["missing_images"], "web_glb": web,
         "detail": {"dense": {k: D[k] for k in ("clipping", "colour", "seam", "pbr")}, "web": {k: W[k] for k in ("clipping", "colour", "seam", "pbr")}}}
    with open(a.out_json, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: m[k] for k in ("clipping_pct_dense", "clipping_pct_web", "albedo_white_srgb_max", "side_seam_delta_e", "isolation_clean")}))


if __name__ == "__main__":
    main()
