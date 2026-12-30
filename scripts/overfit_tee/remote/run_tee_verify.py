#!/usr/bin/env python3
"""H200 side of scripts/overfit_tee/verify_tee.py: CPU metrics next to the locked, monitored render, then merge and sheet."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
GB = "/home/higgs/garment-tee-bench"
PY = f"{GB}/tools/bin/render-python"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("garment", "web-glb", "contract", "out", "name", "track", "mode"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--extra-metrics")
    ap.add_argument("--only")
    ap.add_argument("--samples", default="256")
    a = ap.parse_args()
    out, s = os.path.abspath(a.out), lambda n: os.path.join(HERE, n)
    extra = ["--extra-metrics", a.extra_metrics] if a.extra_metrics else []
    # The light table is part of the cache key: an edited generator can never reuse an old HDRI.
    key = hashlib.sha256(b"".join(open(p, "rb").read() for p in (s("generate_tee_studio_hdri.py"), os.path.join(HERE, "..", "..", "remote", "generate_studio_hdri.py")))).hexdigest()[:12]
    hdri = f"{GB}/cache/tee_studio_{key}.exr"
    if not os.path.isfile(hdri):
        subprocess.run([PY, s("generate_tee_studio_hdri.py"), "--out", hdri], check=True, stdout=subprocess.DEVNULL)
    mj, vj, rj = (os.path.join(out, n) for n in ("metrics.json", "vram_render.json", "render_info.json"))
    metrics = subprocess.Popen([PY, s("verify_tee_metrics.py"), "--garment", a.garment, "--web-glb", a.web_glb, "--contract", a.contract, "--out-json", mj, *extra])
    try:
        code = subprocess.run([os.path.join(HERE, "..", "gpu_lock_h200.sh"), PY, s("vram_monitor_tee.py"), "--out-json", vj, "--label", "tee_verify_render", "--timeout-sec", "3600", "--",
                               PY, s("render_tee_verify.py"), "--garment", a.garment, "--hdri", hdri, "--out-dir", out, "--samples", a.samples, *extra,
                               *(["--only", a.only] if a.only else [])]).returncode
        code = metrics.wait() or code
    finally:
        if metrics.poll() is None:
            metrics.kill()
    if code:
        return code
    sys.path.insert(0, HERE)
    import verify_tee_metrics as tm
    load = lambda p: json.load(open(p))
    m, vram, rd = load(mj), load(vj), load(rj)
    rd["hdri"] = {k: v for k, v in load(os.path.splitext(hdri)[0] + ".json").items() if k in ("pixel_sha256", "white_balance_k", "max_channel_spread", "fill_to_key_ratio", "lights")}
    px = lambda *p: np.asarray(Image.open(os.path.join(out, *p)).convert("RGB")).astype(int)
    exposure = {r["view"]: tm.image_exposure(px("renders", r["view"] + ".png"), px("masks", r["view"] + ".png")) for r in rd["renders"]}
    web = load(os.path.join(out, "web_renders", "web_capture.json"))
    web_exposure = {n: tm.image_exposure(px("web_renders", n + ".png"), px("web_renders", f"mask_{n}.png")) for n in web["views"]}
    worst = lambda e: max((x["clipped_white_pct"] for x in e.values() if x["clipped_white_pct"] is not None), default=None)
    source = "conversion"
    if m["peak_vram_own_gb"] is None:  # nothing was inferred: the only GPU stage is the render
        source = "verify render only"
        for k in ("peak_vram_own_gb", "peak_vram_gpu_gb"):
            m[k] = vram[k]
    m["residual_vram_own_mib"] = max(m["residual_vram_own_mib"] or 0, vram["residual_vram_own_mib"])
    head = {"garment_name": a.name, "track": a.track, "mode": a.mode, "created_at": time.strftime("%Y-%m-%d %H:%M:%S%z"),
            "gate_verdict": None, "gate_verdict_note": "not judged here; the Orchestrator scores independently", "partial_render": bool(a.only)}
    m = {**head, **m, "peak_vram_source": source, "rendered_clipped_white_pct": worst(exposure), "web_clipped_white_pct": worst(web_exposure),
         "r3f_ms_per_frame": web["r3f_ms_per_frame"], "r3f_draw_calls": max(v["draw_calls"] for v in web["views"].values()),
         "r3f_triangles": max(v["triangles"] for v in web["views"].values()), "exposure_detail": {"cycles": exposure, "webgl2": web_exposure},
         "webgl2": web, "render": rd, "vram_render": vram}
    m["threshold_checks"] = tm.threshold_checks(m, load(a.contract))
    with open(mj, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    os.remove(vj), os.remove(rj)
    shutil.rmtree(os.path.join(out, "masks"))
    return subprocess.run([PY, s("render_tee_verify.py"), "--sheet-only", "--out-dir", out]).returncode


if __name__ == "__main__":
    sys.exit(main())
