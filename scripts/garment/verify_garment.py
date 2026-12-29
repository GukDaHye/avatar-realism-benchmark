#!/usr/bin/env python3
"""/verify for garments (local, stdlib only): push -> metrics and locked Cycles render on the H200 -> pull.

  python3 scripts/garment/verify_garment.py --garment <fitted.blend> --web-glb <web.glb> --slot top|outer|skirt|bottom \\
      --name <garment> --track <A|B|C|D|...> --out <dir> [--fabric cotton_shirt] [--extra-metrics <json>]

Exit code 0 means the artifacts were produced. It is NOT a gate PASS.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
GB = "/home/higgs/garment-bench"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]
RSYNC = ["rsync", "-a", "-e", "ssh -o BatchMode=yes", "--exclude=__pycache__", "--exclude=.DS_Store"]


def sh(cmd, check=True):
    code = subprocess.run(cmd).returncode
    if check and code:
        sys.exit(f"command failed ({code}): {' '.join(cmd)}")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", required=True, help="fitted .blend with packed textures and the max_weight_shoulder shape key")
    ap.add_argument("--web-glb", required=True)
    ap.add_argument("--slot", choices=["top", "outer", "skirt", "bottom"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fabric", choices=["wool_blazer", "tweed_skirt", "cotton_shirt"])
    ap.add_argument("--extra-metrics", help="JSON: peak_vram_gb, cold_start_sec, warm_infer_sec, raw_poly_count, licenses, body_mask, closeup_xz")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--only", help="comma-separated views (quick look; marked partial_render)")
    ap.add_argument("--keep-remote", action="store_true")
    a = ap.parse_args()
    for p, ext in ((a.garment, ".blend"), (a.web_glb, ".glb"), (a.extra_metrics, ".json")):
        if p and not (os.path.isfile(p) and p.lower().endswith(ext)):
            ap.error(f"expected an existing {ext} file: {p}")

    # Scripts travel with the run, so parallel worktrees cannot overwrite each other's harness.
    run, q = f"{GB}/tmp/verify_runs/{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}", shlex.quote
    sh(SSH + [HOST, f"mkdir -p {q(run)}/in {q(run)}/out"])
    try:
        sh(RSYNC + [f"{ROOT}/scripts", f"{ROOT}/specs", f"{HOST}:{run}/"])
        args = ["--slot", a.slot, "--name", a.name, "--track", a.track, "--samples", str(a.samples), "--out", f"{run}/out",
                "--contract", f"{run}/specs/garment_contract.json"]
        for flag, path, name in (("--garment", a.garment, "garment.blend"), ("--web-glb", a.web_glb, "web.glb"),
                                 ("--extra-metrics", a.extra_metrics, "extra.json")):
            if path:
                sh(RSYNC + [path, f"{HOST}:{run}/in/{name}"])
                args += [flag, f"{run}/in/{name}"]
        for flag, v in (("--fabric", a.fabric), ("--only", a.only)):
            args += [flag, v] if v else []
        # -tt: if this process dies, the remote side gets SIGHUP and the monitor kills the render.
        sh(SSH + ["-tt", HOST, f"set -a; . {GB}/.env; set +a; cd {q(run)}; "
                  + " ".join(q(x) for x in ["render-python", f"{run}/scripts/garment/remote/run_garment_verify.py", *args])])
        os.makedirs(a.out, exist_ok=True)
        old = os.path.join(a.out, "renders")  # stale renders must not survive next to new metrics
        for f in os.listdir(old) if os.path.isdir(old) else []:
            if f.endswith(".png"):
                os.remove(os.path.join(old, f))
        sh(RSYNC + [f"{HOST}:{run}/out/", a.out.rstrip("/") + "/"])
    finally:
        if a.keep_remote:
            print(f"remote run kept: {HOST}:{run}")
        else:
            sh(SSH + [HOST, f"rm -rf {q(run)}"], check=False)
    with open(os.path.join(a.out, "metrics.json")) as f:
        m = json.load(f)
    keys = ["peak_vram_gb", "peak_vram_source", "cold_start_sec", "warm_infer_sec", "raw_poly_count", "web_poly_count", "web_under_25k",
            "clipping_pct_base", "clipping_pct_max", "temp_input_residuals", "pbr_channels", "roughness_median", "metallic_max", "sheen_weight", "side_seam_delta_e",
            "isolation_clean", "license_flags", "missing_images"]
    print(json.dumps({k: m[k] for k in keys}, indent=2))
    out = os.path.abspath(a.out)
    print(f"metrics:       {out}/metrics.json\ncontact sheet: {out}/contact_sheet.png\nArtifacts only. No gate verdict.")


if __name__ == "__main__":
    main()
