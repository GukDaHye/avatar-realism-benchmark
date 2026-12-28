#!/usr/bin/env python3
"""Run the Track A pipeline on the GPU server, then /verify --mode full. Local Mac entry point.

    python3 scripts/track_a/run_track_a.py [--from observe|fit|textures|assemble|verify] [--to STAGE]

Works only in the track-a remote mirror; the frozen Gate 1 folder is read, never written. Reports facts, no verdict.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOST = os.environ.get("REMOTE_HOST", "higgs-ai@192.168.0.52")
REMOTE = "/home/higgs-ai/projects/avatar-realism-benchmark-track-a"
GATE1 = "/home/higgs-ai/projects/avatar-realism-benchmark/outputs/gate1"
BPY = "/home/higgs-ai/project/3d_poc/.venv-blender/bin/python"
# The remote mirror keeps older Gate 1 renders; the frozen ones are in the main local checkout.
GATE1_RENDERS = os.environ.get("GATE1_RENDERS", "/Users/dahye/orca/projects/avatar-realism-benchmark/outputs/gate1/verify/renders")
D, P, PHOTO = "outputs/track_a", "scripts/remote/track_a", "assets/samples/test_body_fitted.png"
ENV = {**os.environ, "REMOTE_ROOT": REMOTE}

STAGES = [
    ("observe", f"scripts/gpu_lock.sh .venv-ai/bin/python scripts/remote/vram_monitor.py --out-json {D}/vram_observe.json "
                f"--label observe --timeout-sec 900 --wait-below-mib 6000 --wait-timeout-sec 1800 -- "
                f".venv-ai/bin/python {P}/observe_body_photo.py --image {PHOTO} --out-dir {D}"),
    ("fit", f"CUDA_VISIBLE_DEVICES= .venv-ai/bin/python {P}/fit_track_a_body.py --image {PHOTO} --gate1 {GATE1} --dir {D}"),
    ("textures", f"CUDA_VISIBLE_DEVICES= .venv-ai/bin/python {P}/author_body_skin.py --gate1 {GATE1} --dir {D}"),
    ("assemble", f"CUDA_VISIBLE_DEVICES= {BPY} {P}/assemble_track_a.py --gate1 {GATE1} --dir {D}"
                 f" && .venv-ai/bin/python {P}/collect_metrics.py {D}"),
]


def run(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)


def remote(cmd):
    run(["ssh", "-o", "BatchMode=yes", HOST,
         f"cd {REMOTE} && export HF_HOME=/home/higgs-ai/ai-model/hf_cache PYTHONDONTWRITEBYTECODE=1 && {cmd}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [n for n, _ in STAGES] + ["verify"]
    ap.add_argument("--from", dest="start", choices=names, default="observe")
    ap.add_argument("--to", choices=names, default="verify")
    a = ap.parse_args()
    lo, hi = names.index(a.start), names.index(a.to)
    run(["scripts/sync_remote.sh", "push"])
    # .venv-ai is shared read-only with the main mirror
    remote(f"mkdir -p {D} && ln -sfn ../avatar-realism-benchmark/.venv-ai .venv-ai")
    for name, cmd in STAGES[lo:hi + 1]:
        print(f"== {name}", flush=True)
        remote(cmd)
    os.makedirs(f"{ROOT}/{D}", exist_ok=True)
    run(["rsync", "-az", "--exclude=verify", "--exclude=gate1_reference", "--exclude=*.blend1", f"{HOST}:{REMOTE}/{D}/", f"{D}/"])
    if a.to != "verify":
        return
    run([sys.executable, "scripts/verify.py", "--input", f"{D}/track_a_avatar.blend", "--textures", f"{D}/textures",
         "--mode", "full", "--out", f"{D}/verify", "--extra-metrics", f"{D}/stage_metrics.json"])
    remote(f"mkdir -p {D}/verify")
    run(["rsync", "-a", f"{D}/verify/renders", f"{HOST}:{REMOTE}/{D}/verify/"])
    remote(f"mkdir -p {D}/gate1_reference")
    run(["rsync", "-a", GATE1_RENDERS, f"{HOST}:{REMOTE}/{D}/gate1_reference/"])
    remote(f".venv-ai/bin/python {P}/compare_views.py --photo {PHOTO} --verify {D}/verify --gate1 {D}/gate1_reference")
    run(["rsync", "-a", *(f"{HOST}:{REMOTE}/{D}/verify/{n}" for n in
                          ("fitted_vs_track_a.png", "gate1_vs_track_a_face.png", "face_vs_gate1.json")), f"{D}/verify/"])


if __name__ == "__main__":
    main()
