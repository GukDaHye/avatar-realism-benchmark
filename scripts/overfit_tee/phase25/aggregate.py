#!/usr/bin/env python3
"""phase25_metrics.json from the measured parts (local, standard library).   aggregate.py outputs/overfit_tee/phase25"""
import json
import os
import sys

O = sys.argv[1]
J = lambda p: json.load(open(os.path.join(O, p)))
mb = lambda p: round(os.path.getsize(os.path.join(O, p)) / 1e6, 3)
me, mw, ins, web = J("work/measure.json"), J("work/measure_web.json"), J("work/inside.json"), J("work/web/r3f_dynamic.json")["methods"]
rw, wa, co, ex, lic, man = J("work/rwt_stats.json"), J("work/warp_stats.json"), J("work/control_stats.json"), J("work/exposure.json"), J("license_audit_phase25.json"), J("warp_cache/manifest.json")
v = {k: J(f"verify/physics{k}/metrics.json") for k in (1, 2)}
vr = {k: J(f"work/vram/physics{k}.json") for k in (1, 2)}
strain = lambda s: {k: s[k] for k in s if k.startswith("strain")}
vram = lambda d: {k: d[k] for k in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "foreign_peak_mib")}


def common(m, k, webs):
    d = me[m]
    return {"clipping_pct": {"dense": d["clipping_dense"], "web": d["clipping_web"], "browser_geometry": {w: mw[w]["clipping_browser_geometry"] for w in webs}},
            "cloth_vertices_inside_body_winding_number": {"dense_sum_24f": sum(ins[m]["dense"]), "web_sum_24f": sum(ins[m]["web"]), "positive_control_8mm_push_sum_24f": sum(ins[m]["control"])},
            "air_gap_mm": d["air_gap_mm"], "min_clearance_mm_per_frame": d["min_clearance_mm_per_frame"], "swing_mm": d["swing"], "frame_second_difference_p99_mm": d["frame_jerk_p99_mm"],
            "verify": {q: v[k][q] for q in ("albedo_white_srgb_max", "roughness_median", "sheen_weight_web", "side_seam_delta_e", "web_poly_count", "embedded_tex_max_px", "draco_compressed", "rendered_clipped_white_pct", "web_clipped_white_pct", "temp_input_residuals", "isolation_clean")},
            "cycles_clipped_white_pct_max": max(x["clipped_white_pct_of_image"] for n, x in ex.items() if n.startswith(m))}


r = {"phase": "2.5", "input": "Track C, Mode 2 (Gate 2 winner)", "frames": 24, "fps": 24, "gate_verdict": None,
     "temp_input_residuals": max(v[k]["temp_input_residuals"] for k in v), "license_audit_pass": lic["license_audit_pass"] and all(v[k]["license_audit_pass"] for k in v),
     "isolation_clean": all(v[k]["isolation_clean"] for k in v), "isolation_detail": v[2]["isolation_detail"],
     "isolation_note": "Both new home entries come from outside this phase: '=4.49.0' was created 16:39 and is on the do-not-touch list; .cache/thumbnails was created 18:07:55, when this phase ran nothing on the server (browser capture on the Mac) and our jobs write to cache/xdg. Not touched.",
     "physics1_rwt_springbone": {**common("rwt", 1, ["physics1_live", "physics1_baked"]), **strain(rw), "build_and_bake_sec": rw["build_and_bake_sec"], "stages_sec": rw["stages_sec"], "vram": vram(vr[1]), "bones_total": rw["bones_skin"], "spring_bones": rw["spring_bones"], "max_influences": rw["max_influences"],
                                 "rwt": {q: rw[q] for q in ("matched_pct", "smoothed_pct", "distance_threshold_mm", "angle_threshold_deg")}, "spring": rw["spring"], "spring_box_m": rw["box_m"], "rest_guard": rw["rest_guard"], "glb_mb": mb("rwt_glbs/overfit_tee_physics1_rwt_springbone.glb"),
                                 "live_vs_baked_vertices_mm": mw["live_vs_baked_vertices_mm"], "r3f_live": {q: web["physics1_live"][q] for q in ("scene", "garment_only")}, "r3f_baked": {q: web["physics1_baked"][q] for q in ("scene", "garment_only")}},
     "physics2_warp_xpbd": {**common("warp", 2, ["physics2_cache"]), **strain(wa), **{q: wa[q] for q in ("substeps", "iterations", "vertices", "cold_start_sec", "warm_total_sec", "warm_sim_24f_sec", "warm_sim_ms_per_frame", "warm_clearance_and_web_sec", "timing_scope", "rerun_difference_mm", "drop_shoulder_drift_mm", "extra_damping_per_s", "print_bending_factor", "fabric")},
                            "vram": vram(vr[2]), "control_body_at_rest": {"drop_shoulder_drift_mm": co["drop_shoulder_drift_mm"], "strain_p99_per_frame": co["strain_p99_per_frame"]},
                            "cache_mb": man["cache_mb"], "cache_gzip_mb": man["cache_gzip_mb"], "topology_mb": man["topology_mb"], "quantisation_error_max_mm": man["quantisation_error_max_mm"], "loop_jump_f23_to_f00_mm": man["loop_jump_f23_to_f00_mm"], "glb_mb": mb("warp_cache/overfit_tee_physics2_base.glb"), "r3f_cache": {q: web["physics2_cache"][q] for q in ("scene", "garment_only")}},
     "r3f_environment": {q: web["physics1_live"][q] for q in ("webgl_version", "renderer", "user_agent", "three_revision", "size_px")},
     "r3f_note": "Three runs each, fresh Chrome per run. The same file varied between 1.1 and 6.5 ms with the body in the scene; an earlier capture with only the AO strength different gave medians 1.41 (live), 1.43 (cache), 1.11 (baked). The spread is larger than any difference between the methods."}
json.dump(r, open(os.path.join(O, "phase25_metrics.json"), "w"), indent=1)
for n, w in (("physics1_rwt_springbone", ("r3f_live", "r3f_baked")), ("physics2_warp_xpbd", ("r3f_cache",))):
    d = r[n]
    print(n, {q: (d["clipping_pct"][q]["mean"], d["clipping_pct"][q]["peak"]) for q in ("dense", "web")}, d["verify"], d["vram"], "glb", d["glb_mb"], "\n  strain", d["strain_all_edges_pct_p50_p95_p99_max"], max(d["strain_p99_per_frame"]))
    for x in w:
        print("  ", x, {s: (d[x][s]["ms_per_frame_runs"], d[x][s]["ms_per_frame_median_of_runs"], d[x][s]["draw_calls"], d[x][s]["triangles"]) for s in ("scene", "garment_only")})
print(r["temp_input_residuals"], r["license_audit_pass"], r["isolation_clean"])
