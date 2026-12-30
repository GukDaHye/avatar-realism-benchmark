#!/usr/bin/env python3
"""/verify for the overfit tee (local, stdlib only).

  python3 scripts/overfit_tee/verify_tee.py --garment <tee.blend> --web-glb <tee.glb> --name <id> --track "Track C" --mode mode1|mode2 \\
      --out outputs/overfit_tee/<id> [--extra-metrics <json>]

1. Real headless Chrome on this machine renders the web GLB with React Three Fiber (WebGL2) and times it, before anything else runs.
2. The H200 measures both files (CPU) and renders six Cycles views (CUDA, /tmp/gpu_tee.lock), then builds one contact sheet.
Every run needs both halves: without a real GPU WebGL2 context it stops. Exit code 0 means artifacts exist, NOT a gate PASS.
"""
import argparse
import concurrent.futures as cf
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "overfit_tee", "web_verify"))
import serve_and_capture as web  # noqa: E402

HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
GB = "/home/higgs/garment-tee-bench"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]
RSYNC = ["rsync", "-a", "-e", "ssh -o BatchMode=yes", "--exclude=__pycache__", "--exclude=.DS_Store", "--exclude=dist"]
MANNEQUIN = os.path.join(ROOT, "outputs", "mannequin", "gnm_mannequin_base.glb")
HEADLINE = ["clipping_pct_dense", "clipping_pct_web", "airgap_ease_mm", "albedo_white_srgb_max", "rendered_clipped_white_pct", "web_clipped_white_pct", "roughness_median",
            "sheen_weight", "sheen_weight_web", "metallic_max", "side_seam_delta_e", "mode1_back_dark_ink_bleed_pct", "back_ghosting_pct", "web_poly_count", "glb_size_mb", "draco_compressed",
            "embedded_tex_max_px", "r3f_ms_per_frame", "r3f_draw_calls", "peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "cold_start_sec", "warm_infer_sec",
            "temp_input_residuals", "isolation_clean", "license_audit_pass", "missing_images"]


def sh(cmd, check=True):
    code = subprocess.run(cmd).returncode
    if check and code:
        raise SystemExit(f"command failed ({code}): {' '.join(cmd)}")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", required=True, help="fitted .blend with packed textures")
    ap.add_argument("--web-glb", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--mode", required=True, choices=["mode1", "mode2", "smoke"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-metrics", help="JSON: peak_vram_own_gb, peak_vram_gpu_gb, cold_start_sec, warm_infer_sec, raw_poly_count, licenses, loaded_modules, lettering_xyz")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--only", help="comma-separated Cycles views (quick look; marked partial_render)")
    a = ap.parse_args()
    for p, ext in ((a.garment, ".blend"), (a.web_glb, ".glb"), (a.extra_metrics, ".json"), (MANNEQUIN, ".glb")):
        if p and not (os.path.isfile(p) and p.lower().endswith(ext)):
            ap.error(f"expected an existing {ext} file: {p}")
    run, q = f"{GB}/tmp/verify_runs/{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}", shlex.quote
    args = ["--name", a.name, "--track", a.track, "--mode", a.mode, "--samples", str(a.samples), "--out", f"{run}/out", "--contract", f"{run}/specs/overfit_tee/contract.json",
            "--garment", f"{run}/in/garment.blend", "--web-glb", f"{run}/in/web.glb"]
    args += (["--extra-metrics", f"{run}/in/extra.json"] if a.extra_metrics else []) + (["--only", a.only] if a.only else [])
    sh(SSH + [HOST, f"mkdir -p {q(run)}/in {q(run)}/out/web_renders"])
    try:
        with tempfile.TemporaryDirectory(prefix="tee_web_") as shots, cf.ThreadPoolExecutor() as pool:
            web.capture(a.web_glb, shots, MANNEQUIN)  # alone, so that nothing of ours disturbs the frame times
            jobs = [pool.submit(sh, RSYNC + [f"{ROOT}/scripts", f"{ROOT}/specs", f"{HOST}:{run}/"])]
            jobs += [pool.submit(sh, RSYNC + [p, f"{HOST}:{run}/in/{n}"]) for p, n in ((a.garment, "garment.blend"), (a.web_glb, "web.glb"), (a.extra_metrics, "extra.json")) if p]
            for j in jobs:
                j.result()
            sh(RSYNC + [shots + "/", f"{HOST}:{run}/out/web_renders/"])
        # -tt: if this process dies, the remote side gets SIGHUP and the monitor kills the render.
        sh(SSH + ["-tt", HOST, f"set -a; . {GB}/.env; set +a; cd {q(run)}; " + " ".join(q(x) for x in ["render-python", f"{run}/scripts/overfit_tee/remote/run_tee_verify.py", *args])])
        os.makedirs(a.out, exist_ok=True)
        for d in ("renders", "web_renders"):  # stale pictures must not survive next to new metrics
            old = os.path.join(a.out, d)
            for f in os.listdir(old) if os.path.isdir(old) else []:
                if f.endswith(".png"):
                    os.remove(os.path.join(old, f))
        sh(RSYNC + [f"{HOST}:{run}/out/", a.out.rstrip("/") + "/"])
    finally:
        sh(SSH + [HOST, f"rm -rf {q(run)}"], check=False)
    with open(os.path.join(a.out, "metrics.json")) as f:
        m = json.load(f)
    print(json.dumps({k: m[k] for k in HEADLINE}, indent=2))
    out = os.path.abspath(a.out)
    print(f"metrics:       {out}/metrics.json\ncontact sheet: {out}/contact_sheet.png\nArtifacts only. No gate verdict.")


if __name__ == "__main__":
    main()
