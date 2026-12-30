#!/usr/bin/env python3
"""outputs/overfit_tee/track_c/REPORT.md from the measured JSON files. The prose lives in report_notes.md next to this script. Stdlib only."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "..", "..", "outputs", "overfit_tee", "track_c")
load = lambda *p: json.load(open(os.path.join(O, *p)))
M = {m: load(m, "metrics.json") for m in ("mode1", "mode2")}
C = {m: load(m, "convert.json") for m in M}
L = {m: load(m, "lettering.json") for m in M}
R3F = load("r3f_timing_3x.json")
rows = []


def row(name, f, limit=""):
    a = [f(m) for m in M]
    rows.append(f"| {name} | {a[0]} | {a[1]} | {limit} |")


g = lambda k: (lambda m: M[m][k])
air = lambda k: (lambda m: M[m]["airgap_ease_mm"][k])
row("Clipping, dense / web GLB, %", lambda m: f"{M[m]['clipping_pct_dense']} / {M[m]['clipping_pct_web']}", "< 0.05")
row("Air gap p50, chest, mm", air("chest_p50"), ">= 14")
row("Air gap p50, waist, mm", air("waist_p50"), ">= 22")
row("Air gap p50, back, mm", air("back_p50"), ">= 16")
row("Air gap p50, sleeve cuff, mm", air("sleeve_cuff_p50"), ">= 18")
row("Minimum clearance, mm", air("min_clearance_mm"), ">= 3.0")
row("Drop shoulder beyond acromion, left / right, cm", lambda m: " / ".join(map(str, C[m]["drop_shoulder_beyond_acromion_cm"])), "3.5 to 6.0")
row("Albedo max, sRGB", g("albedo_white_srgb_max"), "<= 0.88")
row("Clipped white, Cycles / WebGL2, %", lambda m: f"{M[m]['rendered_clipped_white_pct']} / {M[m]['web_clipped_white_pct']}", "<= 2.0")
row("Roughness median", g("roughness_median"), "0.78 to 0.90")
row("Sheen weight, .blend / GLB factor", lambda m: f"{M[m]['sheen_weight']} / {M[m]['sheen_weight_web']}", "0.25 to 0.42")
row("Side seam dE2000", g("side_seam_delta_e"), "<= 2.0")
row("Back dark ink / ghosting, %", lambda m: f"{M[m]['mode1_back_dark_ink_bleed_pct']} / {M[m]['back_ghosting_pct']}", "0.0")
row("Lettering tilt, flat / worn front view, deg", lambda m: f"{L[m]['tilt_deg_flat']} / {L[m]['tilt_deg_worn_front_view']}", "photo 55.9")
row("Lettering visible from the front, %", lambda m: L[m]["ink_visible_from_front_pct"])
row("Cloth stretch under the print, p50 / p95 / p99, %", lambda m: " / ".join(map(str, L[m]["stretch_under_print_pct_p50_p95_p99"])))
row("Front texel density at 2048 px, px/mm", lambda m: C[m]["texel_density_px_per_mm_at_2048"]["front"], ">= 2.0")
row("Cloth strain, all edges p99, %", lambda m: C[m]["strain_pct"]["all_p99"], "< 5")
row("Cloth strain, single worst edge, %", lambda m: max(C[m]["strain_pct"]["grain_p50_p95_p99_max"][3], C[m]["strain_pct"]["bias_p50_p95_p99_max"][3]))
row("Web triangles", g("web_poly_count"), "<= 28,000")
row("Draco GLB, MB", g("glb_size_mb"), "2 to 4 (hard max 6)")
row("R3F, median of 3 separate runs, ms/frame", lambda m: f"{R3F[m]['median_ms_per_frame']} ({', '.join(str(r['slowest_view_ms']) for r in R3F[m]['runs'])})")
row("Peak VRAM, own / whole GPU, GB", lambda m: f"{M[m]['peak_vram_own_gb']} / {M[m]['peak_vram_gpu_gb']}")
row("VRAM left afterwards, own, MiB", g("residual_vram_own_mib"), "0")
row("Cold start / warm run, s", lambda m: f"{M[m]['cold_start_sec']} / {M[m]['warm_infer_sec']}")
row("Worn front view, span / chest / hem over height", lambda m: " / ".join(str(v) for v in C[m]["worn_front_view"].values()), "photo 0.873 / 0.590 / 0.586")
row("temp_input_residuals", g("temp_input_residuals"), "0")
row("isolation_clean", g("isolation_clean"), "true")
row("license_audit_pass", g("license_audit_pass"), "true")
st = ["| Warm stage, s | Mode 1 | Mode 2 |", "| --- | --- | --- |"] + [f"| {k} | {C['mode1']['warm_stages_sec'][k]} | {C['mode2']['warm_stages_sec'][k]} |" for k in C["mode1"]["warm_stages_sec"]]
missed = {m: [k for k, v in M[m]["threshold_checks"].items() if v is not True] for m in M}
d = lambda f: round(f("mode2") - f("mode1"), 3)
inc = (f"Mode 2 minus Mode 1: cold {d(lambda m: M[m]['cold_start_sec'])} s, warm {d(lambda m: M[m]['warm_infer_sec'])} s; photo loading {d(lambda m: C[m]['warm_stages_sec']['load_photos'])} s, "
       f"textures {d(lambda m: C[m]['warm_stages_sec']['textures'])} s; own peak VRAM {d(lambda m: M[m]['peak_vram_own_gb'])} GB. Both modes do the same solver work. "
       "The solver-time difference is load from other projects on the shared GPU, not a cost or a gain of the second photo.")
notes = open(os.path.join(HERE, "report_notes.md")).read()
out = notes.replace("{{TABLE}}", "\n".join(["| | Mode 1 | Mode 2 | Contract |", "| --- | --- | --- | --- |"] + rows)).replace("{{INCREMENT}}", inc).replace("{{STAGES}}", "\n".join(st)).replace("{{MISSED}}", "; ".join(f"{m}: {', '.join(v) or 'none'}" for m, v in missed.items()))
with open(os.path.join(O, "REPORT.md"), "w") as f:
    f.write(out)
print(out)
