#!/usr/bin/env python3
"""Gate 1 from the local machine (stdlib only): preprocess the six photos, fit the three test meshes, /verify them.

  python3 scripts/garment/phase1/run_gate1.py [--steps preprocess,hygiene,fit,verify]

Exit code 0 means the artifacts were produced. It is NOT a gate PASS.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
OUT = "outputs/gate1_garment"
SYNC = os.path.join(ROOT, "scripts", "garment", "sync_h200.sh")
GARMENTS = {"outer": "wool_blazer", "skirt": "tweed_skirt", "top": "cotton_shirt"}


def run(*cmd):
    if subprocess.run(cmd, cwd=ROOT).returncode:
        sys.exit("failed: " + " ".join(cmd))


def remote(cmd):
    run("ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOST, f"cd /home/higgs/garment-bench/repo && {cmd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="preprocess,hygiene,fit,verify")
    steps = ap.parse_args().steps.split(",")
    run(SYNC, "push")
    if "preprocess" in steps:
        remote("bash scripts/garment/remote/phase1/run_preprocess.sh")
    if "hygiene" in steps:
        remote("bash -c 'set -a; . ../.env; set +a; ../envs/prep/bin/python tests/test_phase1_hygiene.py --out-json " + OUT + "/hygiene_tests.json'")
    if "fit" in steps:
        remote("bash scripts/garment/remote/phase1/run_dummies.sh")
    run(SYNC, "pull", OUT)
    if "verify" in steps:  # metrics run in parallel; renders queue at the GPU lock
        d = os.path.join(ROOT, OUT)
        jobs = {s: subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "garment", "verify_garment.py"), "--garment", f"{d}/dummies/dummy_{s}.blend",
                                     "--web-glb", f"{d}/dummies/dummy_{s}.glb", "--slot", s, "--fabric", f, "--name", f"dummy_{s}", "--track", "fit_test",
                                     "--extra-metrics", f"{d}/dummies/dummy_{s}_extra.json", "--out", f"{d}/verify_{s}"], cwd=ROOT) for s, f in GARMENTS.items()}
        bad = [s for s, p in jobs.items() if p.wait()]
        if bad:
            sys.exit(f"verify failed: {bad}")


if __name__ == "__main__":
    main()
