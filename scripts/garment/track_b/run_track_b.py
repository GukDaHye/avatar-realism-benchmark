#!/usr/bin/env python3
"""Track B (SwiftTailor) from the local machine, stdlib only. Exit code 0 means artifacts exist. It is NOT a gate PASS.

  python3 scripts/garment/track_b/run_track_b.py [--steps explore,select,telemetry,fit,verify,collect]

explore    sample patterns with image-only and image+hint input, three framings (GPU lock held only for the two GPU stages)
select     rank them with the fixed rules of select_pattern.py; tops with a skirt also compete with the skirt panels removed, always after unedited ones
telemetry  run the chosen sample of each garment alone: cold start, three warm repeats, VRAM
fit        photo textures and fit on the mannequin, Mode 1 and Mode 2 (CPU, parallel)
verify     /verify for the six results (metrics in parallel, renders queue at the lock)
collect    final GLBs, pattern previews and license audit into outputs/track_b
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HOST = os.environ.get("H200_HOST", "higgs@172.30.1.212")
WT = "/home/higgs/garment-bench/worktrees/garment-track-b"
OUT = f"{ROOT}/outputs/track_b"
T = "scripts/garment/remote/track_b"
SLOT = {"blazer": ("outer", "wool_blazer"), "skirt": ("skirt", "tweed_skirt"), "shirt": ("top", "cotton_shirt")}
SETS = ("image", "image_body", "round2")
SYNC = [f"{ROOT}/scripts/garment/track_b/sync_track_b.sh"]


def run(cmds):
    """Runs all commands at the same time; stops on any failure."""
    ps = [subprocess.Popen(c, cwd=ROOT) for c in cmds]
    if any([p.wait() for p in ps]):
        sys.exit("a step failed")


def remote(*cmds):
    run([["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOST, f"cd {WT} && set -a && . ../../.env && set +a && {c}"] for c in cmds])


def pull(*rel):
    run([SYNC + ["pull", f"outputs/track_b/{r}"] for r in rel])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="explore,select,telemetry,fit,verify,collect")
    ap.add_argument("--garments", default="blazer,skirt,shirt")
    a = ap.parse_args()
    steps, gs = a.steps.split(","), a.garments.split(",")
    run([SYNC + ["push"]])
    if "explore" in steps:
        remote(f"render-python {T}/render_mannequin_front.py outputs/track_b/mannequin_front.png")
        remote(*[f"{T}/explore.sh ex_{k} scripts/garment/track_b/jobs_explore_{k}.json" for k in SETS])
    if "select" in steps:
        ex = " ".join(f"outputs/track_b/ex_{k}" for k in SETS)
        remote(f"python3 {T}/drop_panels.py outputs/track_b/ed_all {ex} && LD_LIBRARY_PATH=$GB/envs/track_b/lib PYTHONPATH={WT}/vendor/garment-gen/src:{WT}/vendor/GarmentCode "
               f"../../envs/track_b/bin/python {T}/mesh_cpu.py boxmesh outputs/track_b/ed_all".replace("$GB", "/home/higgs/garment-bench"))
        remote(f"render-python {T}/select_pattern.py {ex} outputs/track_b/ed_all --out outputs/track_b/pattern_ranking.json")
        pull("pattern_ranking.json")
        rank = json.load(open(f"{OUT}/pattern_ranking.json"))["ranking"]
        pick = {g: next(r for r in rank if r["garment"] == g and not r["rejected"]) for g in SLOT}
        json.dump({g: {k: r[k] for k in ("name", "dir", "setting", "seed", "score", "removed_panels")} for g, r in pick.items()}, open(f"{ROOT}/scripts/garment/track_b/chosen.json", "w"), indent=1)
    chosen = json.load(open(f"{ROOT}/scripts/garment/track_b/chosen.json"))
    if "telemetry" in steps:
        for g in gs:
            c = chosen[g]
            src = [j for k in SETS for j in json.load(open(f"{ROOT}/scripts/garment/track_b/jobs_explore_{k}.json"))]
            json.dump([next(j for j in src if j["name"] == c["name"]) | ({"drop": ["skirt", "waistband"]} if c["removed_panels"] else {})], open(f"{ROOT}/scripts/garment/track_b/job_{g}.json", "w"), indent=1)
        run([SYNC + ["push"]])
        remote(*[f"{T}/run_infer.sh final_{g} scripts/garment/track_b/job_{g}.json --repeat 3" for g in gs])
    if "fit" in steps:
        remote(" && ".join(f"python3 {T}/collect_job.py {m} {g} {chosen[g]['name']} final_{g}" for m in ("mode1", "mode2") for g in gs))
        remote(*[f"{T}/run_fit.sh {m} " + " ".join(f"{g}=final_{g}/{chosen[g]['name']}/{chosen[g]['name']}" for g in gs) for m in ("mode1", "mode2")])
        pull("mode1", "mode2")
    if "verify" in steps:
        run([[sys.executable, f"{ROOT}/scripts/garment/verify_garment.py", "--garment", f"{OUT}/{m}/{g}/{g}.blend", "--web-glb", f"{OUT}/{m}/{g}/{g}.glb", "--slot", SLOT[g][0], "--fabric", SLOT[g][1],
              "--name", f"{g}_{m}", "--track", "B", "--extra-metrics", f"{OUT}/{m}/{g}/{g}_extra.json", "--out", f"{OUT}/{m}/{g}"] for m in ("mode1", "mode2") for g in gs])
    if "collect" in steps:
        remote(f"../../envs/track_b/bin/python {T}/license_audit.py outputs/track_b/license_audit_track_b.json scripts/garment/track_b/licenses_core.json outputs/track_b/final_{gs[0]}/loaded_modules.json")
        pull("license_audit_track_b.json", "env_freeze.txt", *[f"final_{g}" for g in gs])
        for d in ("final_glbs", "patterns"):
            os.makedirs(f"{OUT}/{d}", exist_ok=True)
        for g in gs:
            n = chosen[g]["name"]
            for m in ("mode1", "mode2"):
                shutil.copy(f"{OUT}/{m}/{g}/{g}.glb", f"{OUT}/final_glbs/{g}_{m}.glb")
            for e in ("_pattern.png", "_pattern.svg", "_specification.json"):
                shutil.copy(f"{OUT}/final_{g}/{n}/{n}{e}", f"{OUT}/patterns/{g}{e}")


if __name__ == "__main__":
    main()
