#!/usr/bin/env python3
"""/verify for one to three worn garment layers (local, stdlib only).

  python3 scripts/multi_layer/verify_ml.py --style untucked|tucked_in --top t.blend t.glb [--bottom b.blend b.glb] [--jacket j.blend j.glb]
      [--occlusion-json occlusion_masks.json] --name <id> --track "Case 2A" --out outputs/multi_layer/<id> [--extra-metrics <json>]

1. Real headless Chrome on this machine renders the separate layer GLBs with React Three Fiber (WebGL2) and times them, before anything else runs.
2. The H200 measures all files (CPU) and renders seven Cycles views (CUDA, /tmp/gpu_multilayer.lock), then builds one contact sheet.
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
sys.path.insert(0, os.path.join(ROOT, "scripts", "multi_layer", "web_verify"))
import serve_and_capture as web  # noqa: E402

HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
GB = "/home/higgs/multi-layer-bench"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]
RSYNC = ["rsync", "-a", "-e", "ssh -o BatchMode=yes", "--exclude=__pycache__", "--exclude=.DS_Store", "--exclude=dist"]
MANNEQUIN = os.path.join(ROOT, "outputs", "mannequin", "gnm_mannequin_base.glb")
HEADLINE = ["style", "body_garment_penetration_pct", "occlusion_mask_active", "albedo_white_srgb_max", "rendered_clipped_white_pct", "web_clipped_white_pct", "r3f_ms_per_frame", "layer_toggle_ms", "layer_swap_ms",
            "r3f_draw_calls", "r3f_triangles", "peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "temp_input_residuals", "isolation_clean", "license_audit_pass", "missing_images", "remote_verify_sec"]
LAYERS = web.LAYERS


def sh(cmd, check=True):
    code = subprocess.run(cmd).returncode
    if check and code:
        raise SystemExit(f"command failed ({code}): {' '.join(cmd)}")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in LAYERS:
        ap.add_argument(f"--{k}", nargs=2, metavar=("BLEND", "GLB"), help="worn .blend with packed textures, and its web .glb")
    ap.add_argument("--style", required=True, choices=["untucked", "tucked_in"])
    ap.add_argument("--occlusion-json", help="format: scripts/multi_layer/remote/ml_occlusion.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-metrics", help="JSON: peak_vram_own_gb, peak_vram_gpu_gb, residual_vram_own_mib, cold_start_sec, warm_infer_sec, licenses, loaded_modules, lettering_xyz")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--only", help="comma-separated Cycles views (quick look; marked partial_render)")
    a = ap.parse_args()
    files = {k: getattr(a, k) for k in LAYERS if getattr(a, k)}
    if not files:
        ap.error("at least one of --top, --bottom, --jacket is required")
    for p, ext in [(x, e) for f in files.values() for x, e in zip(f, (".blend", ".glb"))] + [(a.occlusion_json, ".json"), (a.extra_metrics, ".json"), (MANNEQUIN, ".glb")]:
        if p and not (os.path.isfile(p) and p.lower().endswith(ext)):
            ap.error(f"expected an existing {ext} file: {p}")
    run, q = f"{GB}/tmp/verify_runs/{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}", shlex.quote
    args = ["--name", a.name, "--track", a.track, "--style", a.style, "--samples", str(a.samples), "--out", f"{run}/out", "--contract", f"{run}/specs/multi_layer/contract.json"]
    up = {f"{k}{e}": p for k, f in files.items() for p, e in zip(f, (".blend", ".glb"))}
    for k in files:
        args += [f"--{k}", f"{run}/in/{k}.blend", f"{run}/in/{k}.glb"]
    for opt, p in (("--occlusion-json", a.occlusion_json), ("--extra-metrics", a.extra_metrics)):
        if p:
            up[opt[2:] + ".json"] = p
            args += [opt, f"{run}/in/{opt[2:]}.json"]
    args += ["--only", a.only] if a.only else []
    sh(SSH + [HOST, f"mkdir -p {q(run)}/in {q(run)}/out/web_renders"])
    try:
        with tempfile.TemporaryDirectory(prefix="ml_web_") as shots, cf.ThreadPoolExecutor() as pool:
            web.capture({k: f[1] for k, f in files.items()}, shots, MANNEQUIN, a.occlusion_json)  # alone, so that nothing of ours disturbs the frame times
            jobs = [pool.submit(sh, RSYNC + [f"{ROOT}/scripts", f"{ROOT}/specs", f"{HOST}:{run}/"])]
            jobs += [pool.submit(sh, RSYNC + [p, f"{HOST}:{run}/in/{n}"]) for n, p in up.items()]
            for j in jobs:
                j.result()
            sh(RSYNC + [shots + "/", f"{HOST}:{run}/out/web_renders/"])
        # -tt: if this process dies, the remote side gets SIGHUP and the monitor kills the render.
        sh(SSH + ["-tt", HOST, f"set -a; . {GB}/.env; set +a; cd {q(run)}; " + " ".join(q(x) for x in ["render-python", f"{run}/scripts/multi_layer/remote/run_ml_verify.py", *args])])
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
    print(json.dumps({**{k: m[k] for k in HEADLINE}, "inter_layer_worst_pct_and_raw": {n: [x["worst_pct"], x["worst_pct_raw_unmasked"]] for n, x in m["inter_layer_penetration_pct"]["pairs"].items()},
                      "layers": {k: {q: x[q] for q in ("web_poly_count", "glb_size_mb", "draco_compressed", "roughness_median", "sheen_weight", "sheen_weight_web")} for k, x in m["layers"].items()}}, indent=2))
    out = os.path.abspath(a.out)
    print(f"metrics:       {out}/metrics.json\ncontact sheet: {out}/contact_sheet.png\nArtifacts only. No gate verdict.")


if __name__ == "__main__":
    main()
