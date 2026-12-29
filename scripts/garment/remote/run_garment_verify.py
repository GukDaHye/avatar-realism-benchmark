#!/usr/bin/env python3
"""H200 side of scripts/garment/verify_garment.py: CPU metrics next to the locked, monitored render, then merge and sheet."""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GB = "/home/higgs/garment-bench"
PY = f"{GB}/tools/bin/render-python"
HDRI = f"{GB}/cache/neutral_studio.exr"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("garment", "web-glb", "slot", "out", "name", "track"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--extra-metrics")
    ap.add_argument("--fabric")
    ap.add_argument("--only")
    ap.add_argument("--samples", default="256")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    s = lambda n: os.path.join(HERE, n)
    extra = ["--extra-metrics", a.extra_metrics] if a.extra_metrics else []
    if not os.path.isfile(HDRI):
        subprocess.run([PY, os.path.join(HERE, "..", "..", "remote", "generate_studio_hdri.py"), "--out", HDRI], check=True)
    mj, vj, rj = (os.path.join(out, n) for n in ("metrics.json", "vram_render.json", "render_info.json"))
    metrics = subprocess.Popen([PY, s("verify_garment_metrics.py"), "--garment", a.garment, "--web-glb", a.web_glb, "--contract", a.contract,
                                "--slot", a.slot, "--out-json", mj, *extra, *(["--fabric", a.fabric] if a.fabric else [])])
    try:
        code = subprocess.run([os.path.join(HERE, "..", "gpu_lock_h200.sh"), PY, s("vram_monitor_h200.py"), "--out-json", vj, "--label",
                               "garment_verify_render", "--timeout-sec", "3600", "--", PY, s("render_garment_verify.py"), "--garment", a.garment,
                               "--slot", a.slot, "--hdri", HDRI, "--out-dir", out, "--samples", a.samples, *extra,
                               *(["--only", a.only] if a.only else [])]).returncode
        code = metrics.wait() or code
    finally:
        if metrics.poll() is None:
            metrics.kill()
    if code:
        return code
    load = lambda p: json.load(open(p))
    m, vram, rd = load(mj), load(vj), load(rj)
    rd["hdri"] = {k: v for k, v in load(os.path.splitext(HDRI)[0] + ".json").items() if k in ("pixel_sha256", "white_balance_k", "max_channel_spread")}
    m = {"garment_name": a.name, "track": a.track, "created_at": time.strftime("%Y-%m-%d %H:%M:%S%z"),
         "gate_verdict": None, "gate_verdict_note": "not judged here; the Orchestrator scores independently", "partial_render": bool(a.only), **m}
    if m["peak_vram_gb"] is None:  # nothing was inferred, so the only GPU stage is the render
        m["peak_vram_gb"], m["peak_vram_source"] = vram["peak_vram_gb"], "verify render only"
    else:
        m["peak_vram_source"] = "conversion"
    m["vram_render"], m["render"] = vram, rd
    m["extra_metrics"] = {k: v for k, v in (load(a.extra_metrics) if a.extra_metrics else {}).items() if k != "body_mask"}
    with open(mj, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    os.remove(vj), os.remove(rj)
    return subprocess.run([PY, s("render_garment_verify.py"), "--sheet-only", "--out-dir", out]).returncode


if __name__ == "__main__":
    sys.exit(main())
