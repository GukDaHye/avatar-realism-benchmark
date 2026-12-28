#!/usr/bin/env python3
"""Merge Track A stage reports into stage_metrics.json (input of /verify --extra-metrics). CPU only."""
import json
import sys

d = sys.argv[1]
load = lambda n: json.load(open(f"{d}/{n}.json"))
obs, par, skin, asm = load("vram_observe"), load("track_a_params"), load("body_skin_report"), load("assemble_report")
keys = ("peak_vram_gb", "own_process_peak_mib", "foreign_process_peak_mib", "baseline_vram_mib", "post_exit_vram_mib",
        "residual_vram_delta_mib", "residual_excluding_foreign_mib", "wall_time_sec", "gpu_lock_held")
gpu = {"observe": {k: obs.get(k) for k in keys}}
out = {"peak_vram_gb": obs["peak_vram_gb"], "inference_time_sec": round(obs["wall_time_sec"] + par["fit_time_sec"], 1),
       "residual_excluding_foreign_mib": obs["residual_excluding_foreign_mib"], "gpu_stages": gpu,
       "cpu_stages_sec": {"fit": par["fit_time_sec"], "body_skin": skin["runtime_sec"]},
       "dimensions": par["dimensions"], "pose": par["pose"], "head_transfer": par["head_transfer"],
       "body_skin": skin, "assembly": asm, "body_distortion_metrics": None}
par["vram_and_runtime"] = out["gpu_stages"] | {"fit": {"device": "cpu", "wall_time_sec": par["fit_time_sec"]}}
json.dump(par, open(f"{d}/track_a_params.json", "w"), indent=1)
json.dump(out, open(f"{d}/stage_metrics.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("peak_vram_gb", "inference_time_sec", "residual_excluding_foreign_mib")}))
