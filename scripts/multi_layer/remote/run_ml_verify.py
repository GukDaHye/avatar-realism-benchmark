#!/usr/bin/env python3
"""H200 side of scripts/multi_layer/verify_ml.py: CPU metrics next to the locked, monitored render, then merge and sheet."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ml_guard  # noqa: E402

GB = ml_guard.GB
PY = f"{GB}/tools/bin/render-python"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("contract", "out", "name", "track", "style"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("top", "bottom", "jacket"):
        ap.add_argument(f"--{k}", nargs=2)
    for k in ("occlusion-json", "extra-metrics", "only"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--samples", default="256")
    a = ap.parse_args()
    out, s = os.path.abspath(a.out), lambda n: os.path.join(HERE, n)
    files = {k: getattr(a, k) for k in ("top", "bottom", "jacket") if getattr(a, k)}
    shared = [x for k in ("occlusion_json", "extra_metrics") if getattr(a, k) for x in ("--" + k.replace("_", "-"), getattr(a, k))]
    # Same light table as Part 3. The generator is part of the cache key: an edited one can never reuse an old HDRI.
    gen = os.path.join(HERE, "..", "..", "overfit_tee", "remote", "generate_tee_studio_hdri.py")
    key = hashlib.sha256(b"".join(open(p, "rb").read() for p in (gen, os.path.join(HERE, "..", "..", "remote", "generate_studio_hdri.py")))).hexdigest()[:12]
    hdri = f"{GB}/cache/studio_{key}.exr"
    if not os.path.isfile(hdri):
        subprocess.run([PY, gen, "--out", hdri], check=True, stdout=subprocess.DEVNULL)
    mj, vj, rj = (os.path.join(out, n) for n in ("metrics.json", "vram_render.json", "render_info.json"))
    t0 = time.time()
    metrics = subprocess.Popen([PY, s("verify_ml_metrics.py"), "--style", a.style, "--contract", a.contract, "--out-json", mj, *shared, *[x for k, p in files.items() for x in (f"--{k}", *p)]])
    try:
        code = subprocess.run([os.path.join(HERE, "..", "gpu_lock_h200.sh"), PY, s("vram_monitor_ml.py"), "--out-json", vj, "--label", "ml_verify_render", "--timeout-sec", "3600", "--",
                               PY, s("render_ml_verify.py"), "--hdri", hdri, "--out-dir", out, "--samples", a.samples, *shared, *[x for k, p in files.items() for x in ("--layer", f"{k}={p[0]}")],
                               *(["--only", a.only] if a.only else [])]).returncode
        code = metrics.wait() or code
    finally:
        if metrics.poll() is None:
            metrics.kill()
    if code:
        return code
    import numpy as np
    import verify_ml_metrics as mm
    from PIL import Image
    load = lambda p: json.load(open(p))
    m, vram, rd, c = load(mj), load(vj), load(rj), load(a.contract)
    rd["hdri"] = {k: v for k, v in load(os.path.splitext(hdri)[0] + ".json").items() if k in ("pixel_sha256", "white_balance_k", "max_channel_spread", "fill_to_key_ratio", "lights")}
    px = lambda *p: np.asarray(Image.open(os.path.join(out, *p)).convert("RGB")).astype(int)
    web = load(os.path.join(out, "web_renders", "web_capture.json"))

    def exposure(folder, ids, prefix, views):
        r = {}
        for v in views:
            i, im = px(ids, prefix + v + ".png"), px(folder, v + ".png")
            r[v] = {k: mm.image_exposure(im, mm.layer_pixels(i, k)) for k in files}
        return r
    ex = {"cycles": exposure("renders", "ids", "", [r["view"] for r in rd["renders"]]), "webgl2": exposure("web_renders", "web_renders", "id_", web["views"])}
    worst = lambda e: max((v["top"]["clipped_white_pct"] for v in e.values() if "top" in v and v["top"]["clipped_white_pct"] is not None), default=None)
    source = "conversion"
    if m["peak_vram_own_gb"] is None:  # nothing was inferred: the only GPU stage is the render
        source = "verify render only"
        for k in ("peak_vram_own_gb", "peak_vram_gpu_gb"):
            m[k] = vram[k]
    m["residual_vram_own_mib"] = max(m["residual_vram_own_mib"] or 0, vram["residual_vram_own_mib"])
    # The render is a process of its own: scan the modules it really loaded too.
    hit = mm.hy.banned_matcher(c["license_policy"])
    bad = [{"banned": b, "where": f"loaded module {x} (render)"} for x in rd.pop("loaded_modules") for b in hit(x)]
    m["license_audit"]["banned_found"] += bad
    m["license_audit_pass"] = m["license_audit_pass"] and not bad
    head = {"garment_name": a.name, "track": a.track, "created_at": time.strftime("%Y-%m-%d %H:%M:%S%z"),
            "gate_verdict": None, "gate_verdict_note": "not judged here; the Orchestrator scores independently", "partial_render": bool(a.only)}
    m = {**head, **m, "peak_vram_source": source, "rendered_clipped_white_pct": worst(ex["cycles"]), "web_clipped_white_pct": worst(ex["webgl2"]),
         **{k: web[k] for k in ("r3f_ms_per_frame", "layer_toggle_ms", "layer_swap_ms")}, "r3f_draw_calls": web["draw_calls"], "r3f_triangles": web["triangles_drawn"],
         "exposure_detail": ex, "webgl2": web, "render": rd, "vram_render": vram}
    m["threshold_checks"] = mm.threshold_checks(m, c)
    m["remote_verify_sec"] = round(time.time() - t0, 1)
    with open(mj, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    os.remove(vj), os.remove(rj)
    shutil.rmtree(os.path.join(out, "ids"))
    return subprocess.run([PY, s("render_ml_verify.py"), "--sheet-only", "--out-dir", out]).returncode


if __name__ == "__main__":
    sys.exit(main())
