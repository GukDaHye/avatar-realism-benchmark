#!/usr/bin/env python3
"""/verify entry point (local, stdlib only): push asset -> measure and render on the GPU server -> pull results.

  python3 scripts/verify.py --input <asset.glb|.blend> [--textures <dir>] --mode head|full --out <dir>
                            [--extra-metrics <json>]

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = os.environ.get("REMOTE_HOST", "higgs-ai@192.168.0.52")
REMOTE = os.environ.get("REMOTE_ROOT", "/home/higgs-ai/projects/avatar-realism-benchmark")
BPY = os.environ.get("REMOTE_BPY", "/home/higgs-ai/project/3d_poc/.venv-blender/bin/python")


def sh(cmd, check=True):
    code = subprocess.run(cmd).returncode
    if check and code:
        sys.exit(f"command failed ({code}): {' '.join(cmd)}")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--textures", help="directory with the separate maps and masks")
    ap.add_argument("--mode", choices=["head", "full"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-metrics", help="JSON from earlier stages: peak_vram_gb, inference_time_sec, "
                                            "body_distortion_metrics, ...")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--only", help="comma-separated framings (quick look; marked partial_render)")
    ap.add_argument("--neck-z", type=float, help="seam height in metres for a single-mesh body")
    ap.add_argument("--wait-below-mib", type=int, default=4096,
                    help="wait for the shared GPU to drop below this before rendering (0: do not wait)")
    ap.add_argument("--wait-timeout-sec", type=int, default=1800)
    ap.add_argument("--keep-remote", action="store_true")
    a = ap.parse_args()
    for p, kind in ((a.input, os.path.isfile), (a.extra_metrics, os.path.isfile), (a.textures, os.path.isdir)):
        if p and not kind(p):
            ap.error(f"not found: {p}")
    if os.path.splitext(a.input)[1].lower() not in (".glb", ".blend"):
        ap.error("--input must be .glb or .blend")

    # Scripts travel with the run, so parallel worktrees cannot overwrite each other's harness.
    run = f"{REMOTE}/tmp/verify_runs/{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    ssh = ["ssh", "-o", "BatchMode=yes", HOST]
    q = shlex.quote
    name = os.path.basename(a.input)
    sh(ssh + [f"mkdir -p {q(run)}/asset {q(run)}/out"])
    try:
        ex = ["--exclude=__pycache__", "--exclude=.DS_Store"]
        sh(["rsync", "-a", *ex, f"{ROOT}/scripts", f"{ROOT}/specs", f"{HOST}:{run}/"])
        sh(["rsync", "-a", a.input, f"{HOST}:{run}/asset/"])
        args = ["--input", f"{run}/asset/{name}", "--mode", a.mode, "--spec", f"{run}/specs/skin_spec.json",
                "--out", f"{run}/out", "--samples", str(a.samples),
                "--wait-below-mib", str(a.wait_below_mib), "--wait-timeout-sec", str(a.wait_timeout_sec)]
        if a.textures:
            sh(["rsync", "-a", *ex, a.textures.rstrip("/") + "/", f"{HOST}:{run}/textures/"])
            args += ["--textures", f"{run}/textures"]
        if a.extra_metrics:
            sh(["rsync", "-a", a.extra_metrics, f"{HOST}:{run}/extra_metrics.json"])
            args += ["--extra-metrics", f"{run}/extra_metrics.json"]
        if a.only:
            args += ["--only", a.only]
        if a.neck_z is not None:
            args += ["--neck-z", str(a.neck_z)]
        # -tt: if this process dies, the remote side gets SIGHUP and vram_monitor kills the render.
        cmd = "cd / && PYTHONDONTWRITEBYTECODE=1 " + " ".join(
            q(x) for x in [BPY, f"{run}/scripts/remote/run_verify.py", *args])
        sh(["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOST, cmd])
        os.makedirs(a.out, exist_ok=True)
        # Stale renders must not survive next to new metrics.
        old = os.path.join(a.out, "renders")
        for f in os.listdir(old) if os.path.isdir(old) else []:
            if f.endswith(".png"):
                os.remove(os.path.join(old, f))
        sh(["rsync", "-a", f"{HOST}:{run}/out/", a.out.rstrip("/") + "/"])
    finally:
        if a.keep_remote:
            print(f"remote run kept: {HOST}:{run}")
        else:
            sh(ssh + [f"rm -rf {q(run)}"], check=False)

    with open(os.path.join(a.out, "metrics.json")) as f:
        m = json.load(f)
    keys = ["peak_vram_gb", "residual_vram_delta_mib", "residual_excluding_foreign_mib", "render_time_sec", "vertex_count", "poly_count", "nan_vertices",
            "uv_coverage_pct", "uv_out_of_bounds_pct", "neck_seam_gap_mm", "neck_color_delta_e", "missing_images"]
    print(json.dumps({k: m[k] for k in keys}, indent=2))
    print(f"view_transform: {m['render']['view_transform']}, renders: {len(m['render']['renders'])}")
    print(f"metrics:       {os.path.abspath(a.out)}/metrics.json\ncontact sheet: {os.path.abspath(a.out)}/contact_sheet.png")
    print("Artifacts only. No gate verdict.")


if __name__ == "__main__":
    main()
