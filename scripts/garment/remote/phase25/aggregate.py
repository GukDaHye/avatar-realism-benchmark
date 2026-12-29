#!/usr/bin/env python3
"""Collect all measurements in phase25_metrics.json and license_audit_phase25.json (render-python). No verdicts.

estimated_r3f_frame_ms is an ESTIMATE of what the garment adds to a frame: 5 x the p95 main-thread time measured in Node on the
server (allowance for a slow client CPU) + vertex texture reads / 1e9 per second (assumed GPU). Shading is not included.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import bpy  # noqa: E402,F401
import garment_common as gc  # noqa: E402
import p25  # noqa: E402
import verify_garment_metrics as vm  # noqa: E402

O = "outputs/phase25"
CPU_FACTOR, READS_PER_SEC = 5.0, 1e9
READS = {"rwt": 16, "warp": 4}  # 4 bone matrices x 4 texels; 2 active morph targets x (position + normal)
rd = lambda p: json.load(open(p))


def row(g, bench, common):
    d = f"{p25.WORK}/{g}"
    M, w, r, web = rd(f"{d}/metrics_dynamic.json")["methods"], rd(f"{d}/warp_stats.json"), rd(f"{d}/rwt_stats.json"), rd(f"{d}/warp_web_stats.json")
    vw, vr, b, prep = rd(f"{d}/vram_warp.json"), rd(f"{d}/vram_rwt.json"), bench["garments"][g], rd(f"{d}/prepare_report.json")
    out = {"track": g[0].upper(), "garment": g[2:], "slot": p25.SLOT[g[2:]], "fabric": p25.FABRIC[g[2:]], "prepare": prep, "rwt_license_crosscheck": rd(f"{d}/rwt_crosscheck.json"), "glb_reimport_check": rd(f"{d}/glb_check.json")}
    for m, key in (("rwt", "rwt_springbone"), ("warp", "warp_xpbd")):
        q = M[key]
        c, a = q["clipping"], q["air_gap"]
        js = b["rwt_with_live_springs_ms"] if m == "rwt" else b["warp_morph_mixer_ms"]
        est = CPU_FACTOR * js["p95"] + b["vertices"] * READS[m] / READS_PER_SEC * 1000
        x = dict(air_gap_anchor_median_mm=a["rest_f00"]["anchor_median_mm"], air_gap_ease_median_mm=a["rest_f00"]["ease_median_mm"], air_gap_ease_p75_mm=a["rest_f00"]["ease_p75_mm"],
                 dynamic_clipping_pct_mean=c["mean"], dynamic_clipping_pct_peak=c["peak"], dynamic_clipping_worst_frame=c["worst_frame"] if c["peak"] else None,
                 dynamic_clipping_web_glb_pct_peak=q["clipping_web_glb"]["peak"], hem_swing_amplitude_mm=q["hem"]["swing_amplitude_mm"], wrinkle_curvature_energy=q["wrinkle_curvature_energy"]["mean"])
        if m == "rwt":
            sec = r["rwt_sec"] + r["spring_bake_sec"]
            x.update(h200_cold_sec=r["h200_bake_sec"], h200_warm_sec=round(sec, 3), h200_bake_sec=r["h200_bake_sec"], ms_per_frame=round(r["spring_bake_sec"] / 24 * 1000, 1), peak_vram_gb=vr["peak_vram_gb"], residual_vram_mib=vr["residual_vram_mib"],
                     bone_count=r["bone_count_skin"], body_bones=r["body_bones"], spring_bones=r["spring_bones"], spring_chains=r["spring_chains"], vertex_count=r["vertex_count"], tri_count=r["tri_count"], glb_size_mb=r["glb_size_mb"], vertex_cache_24f_mb=None)
        else:
            x.update(h200_cold_sec=w["cold_start_sec"], h200_warm_sec=w["warm_sim_sec_total"], h200_warm_settle_sec=w["warm_settle_sec"], ms_per_frame=w["warm_sim_ms_per_frame"], peak_vram_gb=vw["peak_vram_gb"], residual_vram_mib=vw["residual_vram_mib"],
                     bone_count=0, vertex_count=web["vertex_count"], tri_count=web["tri_count"], glb_size_mb=web["glb_size_mb"], vertex_cache_24f_mb=web["vertex_cache_24f_mb"], vertex_cache_24f_int16_mb=web["vertex_cache_24f_int16_mb"],
                     morph_texture_gpu_mb=round(web["vertex_count"] * 23 * 32 / 1e6, 2))
        x.update(estimated_r3f_frame_ms=round(est, 3), r3f_main_thread_ms_measured_node=js, draw_calls=1, **common, detail={**q, "stats": r if m == "rwt" else {**w, "web": web}, "vram_monitor": vr if m == "rwt" else vw})
        out[key] = x
    return out


def licences():
    e = [
        ("sentfromspacevr/robust-weight-transfer @682ca2f", "GPL-3.0 (file headers: GPL-2.0-or-later)", "Method 1 weight transfer, run unmodified on the server", "DIFFERS FROM THE TASK AND CLAUDE.md, which say MIT. The repository LICENSE file is GPL v3. Output weights are data; shipping or linking the code in a closed product is the risk.", "high if distributed, low as internal offline tool (legal review needed)"),
        ("rin-23/RobustSkinWeightsTransferCode @a60263c", "MIT", "licence-safe replacement, compared in rwt_license_crosscheck", "Original code of the paper's author; needs libigl", "low"),
        ("libigl 2.6.3", "MPL-2.0", "replacement route; core parts inside the add-on's native library", "File-level copyleft", "low"),
        ("Eigen", "MPL-2.0", "inside the native library", "", "low"), ("robust-laplacian 1.1.0", "MIT", "inside the native library", "", "low"),
        ("geometry-central", "MIT", "inside the native library", "", "low"), ("happly", "MIT", "inside the native library", "", "low"),
        ("warp-lang 1.20.1", "Apache-2.0", "Method 2 GPU kernels", "Read from the installed package metadata. The wheel carries NVIDIA binaries (CUDA runtime parts); the solver itself is our code, warp.sim is not used.", "low"),
        ("GNM v4 body, joints and skin weights (google/gnm-v4)", "Apache-2.0", "body, colliders, weights source", "As recorded in the project's Phase 0 notes", "low"),
        ("numpy 2.6.0", "BSD-3-Clause", "all steps", "", "low"), ("scipy 1.18.1", "BSD-3-Clause", "all steps", "", "low"),
        ("trimesh 5.2.6", "MIT", "installed, not on the final path", "", "low"), ("pygltflib 1.16.5", "MIT", "installed, not on the final path (GLB writer is our code)", "", "low"),
        ("Blender 5.2.6 / bpy", "GPL-3.0", "offline rendering and metrics", "Renders and GLBs are not covered by the GPL; do not ship bpy", "low as offline tool"),
        ("three.js r180", "MIT", "runtime benchmark", "", "low"), ("Node.js 22", "MIT", "runtime benchmark", "", "low"),
        ("ziglang, cmake, ninja", "MIT, BSD-3-Clause, Apache-2.0", "build tools for the native library", "Not shipped", "low"),
    ]
    rows = vm.license_tags([dict(name=n, license=l, used_for=u, notes=t, commercial_risk=k) for n, l, u, t, k in e])
    return dict(scope="Everything on the Phase 2.5 path. Garment inputs come from Track B and C, whose licences are audited in their own reports.",
                finding="The robust weight transfer add-on named in the task is GPL-3.0, not MIT. The MIT original gives nearly the same weights (see rwt_license_crosscheck).",
                non_commercial=[r["name"] for r in rows if "NC" in r["flags"]], korea_excluded=[r["name"] for r in rows if "Korea-excluded" in r["flags"]], paid_apis=[], components=rows)


def main():
    contract = gc.load_contract() if hasattr(gc, "load_contract") else rd("specs/garment_contract.json")
    n, files = vm.temp_residuals(f"{gc.GB}/tmp/inputs")
    clean, iso = vm.isolation(contract)
    bench = rd(f"{p25.WORK}/bench_r3f.json")
    common = dict(isolation_clean=clean, temp_input_residuals=n)
    G = {f"track_{g}": row(g, bench, common) for g in p25.GARMENTS}
    out = dict(phase="2.5", mode="Mode 2 (front + back)", note="Factual measurements, no gate verdict.", frames=24, fps=24,
               definitions=dict(clipping="/verify clipping() on the complete skin (no body mask), per frame; % of skin vertices under the cloth with cloth inside the body", air_gap="distance cloth to skin at F00, first cloth layer; ease = more than 40 mm from the anchors",
                                hem_swing_amplitude_mm="p95 over hem vertices of the horizontal travel from F00 in the frame of the hips, largest frame", wrinkle_curvature_energy="0.5 * sum(angle^2 * 3 l^2 / A) / 3 over a common even mesh, mean of 24 frames",
                                h200_warm_sec="rwt: weights + 24-frame spring bake on the CPU; warp: 24 frames after settling (settling is h200_warm_settle_sec)", h200_cold_sec="process start to first result; warp with an empty kernel cache, settling included",
                                vertex_cache_24f_mb="web mesh, float32 position + normal", estimated_r3f_frame_ms=__doc__.split("\n\n")[1].replace("\n", " ")),
               motion=rd(f"{p25.WORK}/body_motion_24f_report.json"), r3f_benchmark=dict(node=bench["node"], three=bench["three"], frames=bench["frames_timed"]), isolation_clean=clean, isolation_detail=iso, temp_input_residuals=n, temp_input_residual_files=files, garments=G)
    with open(f"{O}/phase25_metrics.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(f"{O}/license_audit_phase25.json", "w") as f:
        json.dump(licences(), f, indent=1)
    print("isolation", clean, {k: v for k, v in iso.items() if v}, "residuals", n)
    for g, r in G.items():
        for k in ("rwt_springbone", "warp_xpbd"):
            q = r[k]
            print("|", g, "|", k, "|", " | ".join(str(q.get(c)) for c in ("air_gap_anchor_median_mm", "air_gap_ease_median_mm", "air_gap_ease_p75_mm", "dynamic_clipping_pct_mean", "dynamic_clipping_pct_peak", "dynamic_clipping_worst_frame", "dynamic_clipping_web_glb_pct_peak", "hem_swing_amplitude_mm", "wrinkle_curvature_energy",
                  "h200_cold_sec", "h200_warm_sec", "h200_warm_settle_sec", "ms_per_frame", "peak_vram_gb", "bone_count", "glb_size_mb", "vertex_cache_24f_mb", "vertex_cache_24f_int16_mb", "estimated_r3f_frame_ms", "residual_vram_mib")), "|", q["detail"]["edge_strain_pct"]["p99"], q["detail"]["edge_strain_pct"]["worst_frame_p99"], "|")


if __name__ == "__main__":
    main()
