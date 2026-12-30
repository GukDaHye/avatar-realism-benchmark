#!/usr/bin/env python3
"""Collects the numbers of Phase 3 into outputs/phase3/phase3_metrics.json and prints the comparison table (markdown). Facts only, no verdict."""
import json
import os

GB = os.environ["GB"]
O = f"{GB}/outputs/phase3"
W = f"{O}/work"
J = lambda p: json.load(open(p))
size = lambda *f: round(sum(os.path.getsize(f"{O}/{x}") for x in f) / 1e6, 3)
rig, sim, strain, man, web, chk = J(f"{W}/rig.json"), J(f"{W}/b_stats.json"), J(f"{W}/strain.json"), J(f"{O}/cache/manifest.json"), J(f"{O}/web/r3f_dynamic.json"), J(f"{W}/browser_check.json")
va, vb, lic, masks = J(f"{W}/vram_a.json"), J(f"{W}/vram_b.json"), J(f"{O}/license_audit_phase3.json"), J(f"{W}/masks.json")
pen = {w: J(f"{W}/measure_{w}.json") for w in ("a_web", "a_dense", "a_live", "b_web", "b_dense", "b_live", "a_untucked", "a_untucked_live")}
B = web["methods"]
A3, B3 = ("top", "bottom", "jacket"), ("top", "bottom", "jacket")
ga, gb = {n: size(f"glb/arch_a_{n}.glb") for n in (*A3, "top_untucked")}, {n: size(f"glb/arch_b_{n}.glb") for n in B3}
cache = {n: round((v["cache_bytes"] + v["topology_bytes"]) / 1e6, 3) for n, v in man["layers"].items()}
sys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import sys  # noqa: E402
sys.path.insert(0, sys_path)
import ml_hygiene as hy  # noqa: E402
clean, iso = hy.isolation(J("specs/multi_layer/contract.json")["remote_isolation"]["foreign_ignored_patterns"])
left = [f for d, _, fs in os.walk(f"{GB}/tmp/inputs") for f in fs]
r = {"phase": "3", "outfit": "Case 3B: tucked tee, trousers, open blazer", "frames": 24, "fps": 24, "motion": {k: v for k, v in J(f"{W}/body_motion_report.json").items() if k != "loaded_modules"},
     "arch_a": {"build_sec": rig["build_sec"], "build_stages_sec": rig["stages_sec"], "build_vram": va, "glb_mb": ga, "glb_mb_outfit": round(sum(ga[n] for n in A3), 3), "masks_json_kb": round(os.path.getsize(f"{O}/glb/arch_a_occlusion_masks.json") / 1e3, 1),
                "weights": rig["weights"], "harmonised_smoothing": rig["harmonised_smoothing"], "springs": rig["springs"], "guard": rig["guard"], "web": rig["web"], "strain": {k: v for k, v in strain.items() if k[0] == "a"}},
     "arch_b": {"cold_start_sec": sim["cold_start_sec"], "cold_setup_sec": sim["cold_setup_sec"], "cold_layers_sec": sim["cold_layers_sec"], "warm_total_sec": sim["warm_total_sec"], "warm_layers_sec": sim["warm_layers_sec"], "timing_scope": sim["timing_scope"], "vram": vb,
                "base_glb_mb": gb, "cache_and_topology_mb": cache, "total_mb": round(sum(gb.values()) + sum(cache.values()), 3), "rerun_difference_mm": sim["rerun_difference_mm"], "speed_p99_m_s": sim["speed_p99_m_s"], "clearance_moved_max_mm": {k: max(v) for k, v in sim["clearance_moved_max_mm"].items()},
                "quantisation_error_max_mm": {n: v["quantisation_error_max_mm"] for n, v in man["layers"].items()}, "loop_jump_f23_to_f00_mm": {n: v["loop_jump_f23_to_f00_mm"] for n, v in man["layers"].items()}, "strain": {k: v for k, v in strain.items() if k[0] == "b"},
                "solver": {k: sim[k] for k in ("substeps", "iterations", "motion_parameters", "canvas_pull_per_substep", "print_bending_factor", "fastened_vertices", "vertices")}},
     "body_glb_mb": size("glb/body.glb"), "penetration_24_frames": pen, "occlusion_masks_triangles": masks, "browser": web, "browser_positions_against_files": chk, "live_springs": J(f"{W}/live_springs.json"),
     "temp_input_residuals": len(left), "isolation_clean": clean, "isolation_detail": iso, "license_audit_pass": lic["license_audit_pass"]}
json.dump(r, open(f"{O}/phase3_metrics.json", "w"), indent=1)

mp = lambda w, s, n, q="": "{:.4f} / {:.4f}".format(*(pen[w][s][n][q][k] if q else pen[w][s][n][k] for k in ("mean", "peak")))
print("| 24 frames, mean / peak % | A web masked | A web raw | A browser (live springs) | A sim. grid raw | B web masked | B web raw | B browser | B sim. grid raw |\n|---|---|---|---|---|---|---|---|---|")
for s, n in [("body", x) for x in A3] + [("pairs", x) for x in ("top_vs_bottom", "top_vs_jacket", "bottom_vs_jacket")]:
    print(f"| {('body vs ' + n) if s == 'body' else n} |", " | ".join(mp(f"{a}_{g}", s, n, q) for a in "ab" for g, q in (("web", ""), ("web", "raw_unmasked"), ("live", ""), ("dense", "raw_unmasked"))), "|")
print("\nuntucked tee:", {n: (mp("a_untucked", s, n), mp("a_untucked_live", s, n)) for s in ("body", "pairs") for n in pen["a_untucked"][s]})
print("\nintersecting triangles, largest of 24 frames:", {w: {n: (max(d["intersecting_triangles"]), max(d["intersecting_triangles_raw"])) for n, d in p["pairs"].items()} for w, p in pen.items()})
print("\nover waistband peak %:", {w: p["pairs"]["top_vs_bottom"]["over_waistband_rim_pct"]["peak"] for w, p in pen.items()})
print("\nstrain:", {k: (v["all_edges_pct_p50_p95_p99_max"], v["added_to_f00_pct_p99"], f"F{v['p99_worst_frame']:02d}", max(v["p99_per_frame"]), max(v["edges_over_50_pct_per_frame"]), v["edges"]) for k, v in strain.items()})
print("\nA", {k: r["arch_a"][k] for k in ("build_sec", "build_stages_sec", "glb_mb", "glb_mb_outfit", "masks_json_kb")}, va)
print("\nB", {k: r["arch_b"][k] for k in ("cold_start_sec", "cold_setup_sec", "cold_layers_sec", "warm_total_sec", "warm_layers_sec", "base_glb_mb", "cache_and_topology_mb", "total_mb", "rerun_difference_mm", "clearance_moved_max_mm", "loop_jump_f23_to_f00_mm")}, vb)
print("\nbody", r["body_glb_mb"], "clean", clean, "left", len(left), "licence", lic["license_audit_pass"])
for m, d in B.items():
    print("\n", m, {s: {k: d[s][k] for k in ("ms_per_frame_runs", "ms_per_frame_median_of_runs", "animation_update_ms_median", "paced_interval_ms_median", "paced_interval_ms_p95", "paced_over_20_ms_pct", "draw_calls", "load_ms")} for s in ("scene", "garments_only")}, d["plain_frame_ms"], d["toggle_ms"], d["top_swap_ms"], d["triangles_drawn"])
print("\nbrowser check", {m: {k: (v["p99_mm"], v["max_mm"]) for k, v in d.items()} for m, d in chk.items()})
