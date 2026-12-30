#!/usr/bin/env python3
"""Telemetry + licence audit -> the --extra-metrics file of verify_tee.py, one per mode. Local, stdlib.
  python3 scripts/overfit_tee/track_a_extra.py outputs/overfit_tee/track_a
Mode 1 = TRELLIS.2 inference (timing run). Mode 2 = the same inference plus its own photo step, so its times are sums of measured parts."""
import json
import os
import sys

R = sys.argv[1]
T = lambda n: json.load(open(os.path.join(R, "telemetry", f"{n}.json")))
inf, low, f1, f2 = T("timing"), T("m1024_lowvram"), T("finish_mode1"), T("finish_mode2")
audit = json.load(open(os.path.join(R, "license_audit_track_a.json")))
lic = [{k: x[k] for k in ("name", "license", "role") if k in x} for g in ("weights", "code", "packages") for x in audit[g]]
seed = inf["child_stats"]["seeds"]["42"]
shell = json.load(open(os.path.join(R, "shell_report.json")))["seconds_total"]
delta = {"mode2_step_sec": f2["wall_time_sec"], "mode1_step_sec": f1["wall_time_sec"], "extra_sec": round(f2["wall_time_sec"] - f1["wall_time_sec"], 2),
         "extra_peak_vram_own_mib": f2["peak_vram_own_mib"] - f1["peak_vram_own_mib"], "gpu_model_calls": 0, "note": "no second TRELLIS.2 run; both modes share one inference and one shell"}
for m, f in (("mode1", f1), ("mode2", f2)):
    out = {"peak_vram_own_gb": max(inf["peak_vram_own_gb"], f["peak_vram_own_gb"]), "peak_vram_gpu_gb": max(inf["peak_vram_gpu_gb"], f["peak_vram_gpu_gb"]),
           "residual_vram_own_mib": max(inf["residual_vram_own_mib"], f["residual_vram_own_mib"]), "cold_start_sec": inf["cold_start_sec"], "warm_infer_sec": inf["warm_infer_sec"],
           "raw_poly_count": seed["raw_poly_count"], "licenses": lic, "loaded_modules": audit["loaded_top_level_modules"],
           "timing_detail": {"scope": "cold/warm = TRELLIS.2 inference only", "warm_runs_sec": seed["warm_infer_sec"], "shell_build_sec": shell, "texture_step_sec": f["wall_time_sec"],
                             "foreign_gpu_job_active": inf["foreign_active"], "foreign_peak_mib": inf["foreign_peak_mib"]},
           "low_vram": {k: low[k] for k in ("peak_vram_own_gb", "cold_start_sec", "warm_infer_sec")}, "mode2_delta": delta}
    with open(os.path.join(R, f"extra_{m}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
print(json.dumps(delta))
