#!/usr/bin/env python3
"""Server side of scripts/verify.py: CPU metrics -> locked + monitored GPU render -> merge -> contact sheet.

Every stage is its own subprocess, so no stage can hold VRAM for the next one.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    code = subprocess.run(cmd).returncode
    if code:
        sys.exit(code)


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--textures")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--extra-metrics")
    ap.add_argument("--mode", choices=["head", "full"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="512")
    ap.add_argument("--only")
    ap.add_argument("--neck-z")
    ap.add_argument("--wait-below-mib", default="4096")
    ap.add_argument("--wait-timeout-sec", default="1800")
    a = ap.parse_args()
    py, out = sys.executable, os.path.abspath(a.out)
    renders = os.path.join(out, "renders")
    os.makedirs(renders, exist_ok=True)
    script = lambda n: os.path.join(HERE, n)
    tex = ["--textures", a.textures] if a.textures else []

    hdri = os.path.join(out, "neutral_studio.exr")
    run([py, script("generate_studio_hdri.py"), "--out", hdri])
    mesh_json, vram_json = os.path.join(out, "mesh_metrics.json"), os.path.join(out, "vram_render.json")
    run([py, script("verify_mesh_metrics.py"), "--input", a.input, *tex, "--spec", a.spec, "--mode", a.mode,
         "--out-json", mesh_json, *(["--neck-z", a.neck_z] if a.neck_z else [])])
    run([os.path.join(HERE, "..", "gpu_lock.sh"), py, script("vram_monitor.py"), "--out-json", vram_json,
         "--label", "verify_render", "--timeout-sec", "3600",
         "--wait-below-mib", a.wait_below_mib, "--wait-timeout-sec", a.wait_timeout_sec, "--",
         py, script("render_verify_bpy.py"), "--input", a.input, *tex, "--hdri", hdri, "--mesh-metrics", mesh_json,
         "--mode", a.mode, "--out-dir", renders, "--samples", a.samples, *(["--only", a.only] if a.only else [])])

    mesh, vram = load(mesh_json), load(vram_json)
    render = load(os.path.join(renders, "render_info.json"))
    render["hdri"] = load(os.path.splitext(hdri)[0] + ".json")
    render["hdri"].pop("path")
    extra = load(a.extra_metrics) if a.extra_metrics else {}
    peaks = {"verify_render": vram["peak_vram_gb"]}
    if isinstance(extra.get("peak_vram_gb"), (int, float)):
        peaks["extra_metrics"] = extra["peak_vram_gb"]
    peak = max(peaks.values())
    metrics = {
        "asset": os.path.basename(a.input), "mode": a.mode, "created_at": time.strftime("%Y-%m-%d %H:%M:%S%z"),
        "gate_verdict": None, "gate_verdict_note": "not judged here; the Orchestrator scores independently",
        "partial_render": bool(a.only),
        "peak_vram_gb": peak, "peak_vram_gb_by_stage": peaks, "vram_under_15gb": peak < 15.0,
        "residual_vram_delta_mib": vram["residual_vram_delta_mib"],
        "residual_excluding_foreign_mib": vram["residual_excluding_foreign_mib"],
        "inference_time_sec": extra.get("inference_time_sec"), "render_time_sec": vram["wall_time_sec"],
        **{k: v for k, v in mesh.items() if k not in ("input", "mode")},
        "body_distortion_metrics": extra.get("body_distortion_metrics"),
        "vram": vram, "render": render, "extra_metrics": extra or None}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    for p in (mesh_json, vram_json, hdri, os.path.splitext(hdri)[0] + ".json", os.path.join(renders, "render_info.json")):
        os.remove(p)
    run([py, script("build_contact_sheet.py"), out])


if __name__ == "__main__":
    main()
