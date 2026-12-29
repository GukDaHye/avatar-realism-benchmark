#!/usr/bin/env python3
"""Track D, local side (stdlib only).

  run_track_d.py push            code -> H200 worktree
  run_track_d.py pull            fitted garments and reports -> outputs/track_d
  run_track_d.py verify [mode1/blazer ...]   /verify for all six results, metrics in parallel; the renders queue on the GPU lock
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
WT = "/home/higgs/garment-bench/worktrees/garment-track-d"
RS = ["rsync", "-az", "-e", "ssh -o BatchMode=yes", "--exclude=__pycache__", "--exclude=.DS_Store"]
SLOT = {"blazer": ("outer", "wool_blazer"), "skirt": ("skirt", "tweed_skirt"), "shirt": ("top", "cotton_shirt")}
OUT = os.path.join(ROOT, "outputs", "track_d")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "push":
        return subprocess.run(RS + [f"{ROOT}/scripts", f"{ROOT}/specs", f"{HOST}:{WT}/"]).returncode
    if what == "pull":
        os.makedirs(OUT, exist_ok=True)
        return subprocess.run(RS + ["--exclude=*.npz", "--exclude=*_vertex_colour.glb", f"{HOST}:{WT}/outputs/track_d/", OUT + "/"]).returncode
    if what != "verify":
        sys.exit(__doc__)
    todo = sys.argv[2:] or [f"{m}/{g}" for m in ("mode1", "mode2") for g in SLOT]
    os.makedirs(f"{OUT}/final_glbs", exist_ok=True)
    jobs = []
    for x in todo:
        mode, g = x.split("/")
        d = f"{OUT}/{mode}/{g}"
        shutil.copyfile(f"{d}/{g}.glb", f"{OUT}/final_glbs/{g}_{mode}.glb")
        log = open(f"{d}/verify.log", "w")
        jobs.append((x, subprocess.Popen(
            [sys.executable, f"{ROOT}/scripts/garment/verify_garment.py", "--garment", f"{d}/{g}.blend", "--web-glb", f"{d}/{g}.glb", "--slot", SLOT[g][0],
             "--fabric", SLOT[g][1], "--name", f"{g}_{mode}", "--track", "D", "--out", d, "--extra-metrics", f"{d}/{g}_extra.json"],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)))
    bad = [x for x, p in jobs if p.wait()]
    print("verify finished" + (f", failed: {bad}" if bad else ": all artifacts written"))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
