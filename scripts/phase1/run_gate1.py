#!/usr/bin/env python3
"""Run the Phase 1 (Gate 1) head pipeline on the GPU server, then /verify. Local Mac entry point.

    python3 scripts/phase1/run_gate1.py [--from fit|segment|textures|layers|assemble|verify] [--no-verify]

Each stage is its own remote process; GPU stages hold /tmp/gpu_bench.lock under vram_monitor. Reports facts, no verdict.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOST = os.environ.get("REMOTE_HOST", "higgs-ai@192.168.0.52")
REMOTE = "/home/higgs-ai/projects/avatar-realism-benchmark"
BPY = "/home/higgs-ai/project/3d_poc/.venv-blender/bin/python"
D, P, SELFIE = "outputs/gate1", "scripts/remote/phase1", "assets/samples/test_selfie.png"


def gpu(label, cmd):
    return (f"scripts/gpu_lock.sh .venv-ai/bin/python scripts/remote/vram_monitor.py --out-json {D}/vram_{label}.json "
            f"--label {label} --timeout-sec 900 --wait-below-mib 6000 --wait-timeout-sec 900 -- {cmd}")


STAGES = [
    ("fit", gpu("fit", f".venv-gnm/bin/python {P}/fit_gnm_head.py --image {SELFIE} --out-dir {D} --fov 53 --steps 1000")),
    ("segment", gpu("segment", f".venv-ai/bin/python {P}/segment_photo.py --image {SELFIE} --out {D}/photo_masks.npz")),
    ("textures", f".venv-ai/bin/python {P}/build_skin_textures.py --image {SELFIE} --dir {D}"),
    ("layers", f".venv-ai/bin/python {P}/author_skin_layers.py --dir {D}"),
    ("assemble", f"{BPY} {P}/assemble_gate1_head.py --dir {D}"),
]


def run(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT)


def remote(cmd):
    run(["ssh", "-o", "BatchMode=yes", HOST,
         f"cd {REMOTE} && export HF_HOME=/home/higgs-ai/ai-model/hf_cache PYTHONDONTWRITEBYTECODE=1 && {cmd}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [n for n, _ in STAGES] + ["verify"]
    ap.add_argument("--from", dest="start", choices=names, default="fit")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    run(["scripts/sync_remote.sh", "push"])
    remote(f"mkdir -p {D}")
    for name, cmd in STAGES[names.index(a.start):]:
        print(f"== {name}", flush=True)
        remote(cmd)
    remote(f".venv-ai/bin/python {P}/collect_metrics.py stages {D}")
    os.makedirs(f"{ROOT}/{D}", exist_ok=True)
    run(["rsync", "-az", "--exclude=verify", "--exclude=*.blend1", "--exclude=_work.npz", f"{HOST}:{REMOTE}/{D}/", f"{D}/"])
    if a.no_verify:
        return
    run([sys.executable, "scripts/verify.py", "--input", f"{D}/gnm_head_gate1.blend", "--textures", f"{D}/textures",
         "--mode", "head", "--out", f"{D}/verify", "--extra-metrics", f"{D}/stage_metrics.json"])
    front = f"{D}/verify/renders/face_closeup_front.png"
    remote(f"mkdir -p {D}/verify/renders")
    run(["rsync", "-a", front, f"{HOST}:{REMOTE}/{front}"])
    remote(f".venv-ai/bin/python {P}/collect_metrics.py compare {SELFIE} {front} {D}/verify/selfie_vs_render.png")
    run(["rsync", "-a", f"{HOST}:{REMOTE}/{D}/verify/selfie_vs_render.png", f"{D}/verify/"])


if __name__ == "__main__":
    main()
