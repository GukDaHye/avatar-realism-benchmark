#!/usr/bin/env python3
"""Track B, one command from the Mac (stdlib only): SAM 3D Body -> MHR -> A-pose -> Gate 1 head -> /verify.

    python3 scripts/track_b/run_track_b.py [--from prepare|infer|pose|stitch|distortion|verify|compare] [--check-only]

Exit code 0: all artifacts were produced (NOT a gate verdict). 3: the Hugging Face repos are still gated; then
outputs/track_b/BLOCKED_HF_GATED.json is written after the environment check and the unit tests. Nothing replaces
the gated model. Every remote GPU process holds /tmp/gpu_bench.lock and is logged by vram_monitor.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOST = os.environ.get("REMOTE_HOST", "higgs-ai@192.168.0.52")
REMOTE = "/home/higgs-ai/projects/avatar-realism-benchmark-track-b"  # never the main or track-a mirror
ENV = {**os.environ, "REMOTE_ROOT": REMOTE, "REMOTE_HOST": HOST}
BPY = "/home/higgs-ai/project/3d_poc/.venv-blender/bin/python"
D, P, PY = "outputs/track_b", "scripts/remote/track_b", ".venv-sam3d/bin/python"
NAMES = ("fitted", "loose")
STAGES = ["prepare", "infer", "pose", "stitch", "distortion", "verify", "compare"]
GATE1_RENDERS = os.environ.get("GATE1_RENDERS", "/Users/dahye/orca/projects/avatar-realism-benchmark/outputs/gate1/"
                               "verify/renders")  # the local frozen folder; the remote copy is older
DETECTOR = "tmp/weights/model_final_f05665.pkl"
DETECTOR_URL = ("https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/"
                "model_final_f05665.pkl")


def run(cmd, check=True):
    code = subprocess.run(cmd, cwd=ROOT, env=ENV).returncode
    if check and code:
        sys.exit(f"command failed ({code}): {' '.join(cmd)[:400]}")
    return code


def remote(cmd, check=True):
    # -tt: if this process dies, the remote side gets SIGHUP and vram_monitor ends its GPU child.
    return run(["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOST,
                f"cd {REMOTE} && export HF_HOME=/home/higgs-ai/ai-model/hf_cache PYTHONDONTWRITEBYTECODE=1 && {cmd}"], check)


def gpu(label, cmd, below=6000):
    return (f"scripts/gpu_lock.sh python3 scripts/remote/vram_monitor.py --out-json {D}/vram_{label}.json "
            f"--label {label} --timeout-sec 1200 --wait-below-mib {below} --wait-timeout-sec 1800 -- {cmd}")


def pull(*names):
    os.makedirs(f"{ROOT}/{D}", exist_ok=True)
    run(["rsync", "-az", "--exclude=*.blend1", "--exclude=verify_*", *[f"{HOST}:{REMOTE}/{D}/{n}" for n in names], f"{D}/"])


def load(name):
    with open(f"{ROOT}/{D}/{name}") as f:
        return json.load(f)


def save(name, data):
    os.makedirs(f"{ROOT}/{D}", exist_ok=True)
    with open(f"{ROOT}/{D}/{name}", "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def blocked(access):
    """Repos are gated: prove that everything else is ready, and record how to resume."""
    env_code = remote(gpu("env_check", f"{PY} {P}/check_env.py --out-json {D}/env_check.json"), check=False)
    # CPU tests on the server: they need the Track B environment and, for the rig tests, the public MHR model.
    test_code = remote(f"CUDA_VISIBLE_DEVICES= {PY} -m pytest -q -p no:cacheprovider tests/test_track_b_units.py "
                       f"--junitxml={D}/unit_tests.xml", check=False)
    pull("env_check.json", "vram_env_check.json", "unit_tests.xml", "venv_sam3d_freeze.txt")
    env, vram = load("env_check.json"), load("vram_env_check.json")
    import xml.etree.ElementTree as ET
    suite = next(ET.parse(f"{ROOT}/{D}/unit_tests.xml").iter("testsuite")).attrib
    count = {k: int(suite[k]) for k in ("tests", "failures", "errors", "skipped")}
    commit = subprocess.run(["ssh", HOST, f"git -C {REMOTE}/vendor/sam-3d-body rev-parse HEAD"], capture_output=True,
                            text=True).stdout.strip()
    save("BLOCKED_HF_GATED.json", {
        "status": "BLOCKED", "blocker": "Hard Blocker #1: Hugging Face gated access not approved",
        "checked_at": access["checked_at"], "hf_username": access["hf_username"],
        "repos": {k: {"url": v["url"], "http_status": v["http_status"],
                      "files": {f: x["http_status"] for f, x in v["files"].items()}}
                  for k, v in access["repos"].items()},
        "user_action": f"Log in to Hugging Face as {access['hf_username']}, open one of the URLs above "
                       "(dinov3 is preferred), and request access. Approval is manual on Meta's side.",
        "environment": {
            "remote_root": f"{HOST}:{REMOTE}", "sam_3d_body_repo_cloned": bool(commit), "sam_3d_body_commit": commit,
            "venv": f"{REMOTE}/.venv-sam3d", "venv_ready": env_code == 0 and env["ready"],
            "torch": env.get("torch"), "device": env.get("device"), "cuda_kernels_ok": env.get("cuda_kernels_ok"),
            "sm_120_in_arch_list": "sm_120" in env.get("arch_list", []),
            "env_check_peak_vram_gb": vram["peak_vram_gb"], "env_check_own_peak_mib": vram["own_process_peak_mib"],
            "env_check_residual_excluding_foreign_mib": vram["residual_excluding_foreign_mib"], "errors": env["errors"]},
        "unit_tests_passed": test_code == 0 and count["tests"] > count["skipped"], "unit_tests": count,
        "not_verified": ["SAM 3D Body inference, its VRAM and its runtime (needs the gated weights)",
                         "everything that depends on the predicted bodies: avatars, neck metrics, distortion, /verify"],
        "substitute_model_used": None, "avatar_outputs_written": False,
        "resume_command": "python3 scripts/track_b/run_track_b.py", "resume_cwd": ROOT})
    print(f"\nBLOCKED: Hugging Face access. Details: {D}/BLOCKED_HF_GATED.json")
    return 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default="prepare")
    ap.add_argument("--check-only", action="store_true", help="only report Hugging Face access")
    ap.add_argument("--fov", choices=["default", "moge2"], default="default",
                    help="moge2: optional FOV estimator, weights CC BY-NC-SA 4.0 (non-commercial only)")
    ap.add_argument("--samples", type=int, help="quick preview; omit for the submitted /verify renders")
    a = ap.parse_args()
    todo = STAGES[STAGES.index(a.start):]
    run(["scripts/sync_remote.sh", "push"])
    code = remote(f"mkdir -p {D} && python3 {P}/check_hf_access.py --out-json {D}/hf_access.json", check=False)
    if code not in (0, 3):
        sys.exit(f"Hugging Face could not be checked (exit {code}); this is not a gating answer")
    pull("hf_access.json")
    access = load("hf_access.json")
    if a.check_only:
        return code
    remote(f"bash {P}/setup_sam3d_env.sh")
    if code == 3:
        return blocked(access)
    stale = f"{ROOT}/{D}/BLOCKED_HF_GATED.json"
    if os.path.exists(stale):
        os.remove(stale)
    remote(f"rm -f {D}/BLOCKED_HF_GATED.json")  # otherwise pull() brings it back

    repo, t0 = access["selected_repo"], time.time()
    raw = lambda n: f"{D}/raw_mhr_{n}"
    image = lambda n: f"assets/samples/test_body_{n}.png"
    moge = "; s('microsoft/moge-2-vitl-normal')" if a.fov == "moge2" else ""
    if {"prepare", "infer"} & set(todo):  # downloads happen before the GPU lock is taken
        remote(f"mkdir -p tmp/weights && ([ -s {DETECTOR} ] || (curl -sfL -o {DETECTOR}.part {DETECTOR_URL} && "
               f"mv {DETECTOR}.part {DETECTOR})) && {PY} -c \"from huggingface_hub import snapshot_download as s; "
               f"s('{repo}'){moge}\"")
    for stage in ("prepare", "infer"):
        for n in NAMES if stage in todo else ():
            print(f"== {stage} {n}", flush=True)
            remote(gpu(f"{stage}_{n}", f"{PY} {P}/run_sam3d_body.py --stage {stage} --image {image(n)} --out {raw(n)} "
                                       f"--repo {repo} --detector-dir tmp/weights --fov {a.fov}"))
    # CPU stages. Bodies are independent, so each stage handles both at the same time; one failure fails the stage.
    both = lambda cmds: "pids=; " + " ".join(f"( {c} ) & pids=\"$pids $!\";" for c in cmds) + \
        " r=0; for p in $pids; do wait $p || r=1; done; exit $r"
    if "pose" in todo:
        remote(both(f"CUDA_VISIBLE_DEVICES= {PY} {P}/normalize_apose_and_stitch.py --stage pose --name {n} --out {D}"
                    for n in NAMES))
    cmds = [f"{BPY} {P}/normalize_apose_and_stitch.py --stage stitch --name {n} --out {D}" for n in NAMES
            if "stitch" in todo]
    if "distortion" in todo:
        cmds.append(f"CUDA_VISIBLE_DEVICES= {PY} {P}/measure_body_distortion.py --dir {D}")
    if cmds:
        remote(both(cmds))
    pull("")

    distortion, stitch = load("body_distortion_metrics.json"), load("stitch_metrics.json")
    vram = {f"{s}_{n}": load(f"vram_{s}_{n}.json") for s in ("prepare", "infer") for n in NAMES}
    jobs = []  # both /verify runs at once: transfers and CPU metrics overlap, the GPU lock serialises the renders
    for n in NAMES if "verify" in todo else ():
        info = load(f"raw_mhr_{n}/inference.json")
        own = {k: v for k, v in vram.items() if k.endswith(n)}
        save(f"stage_metrics_{n}.json", {
            "peak_vram_gb": max(v["peak_vram_gb"] for v in own.values()), "inference_time_sec": info["inference_time_sec"],
            "model": info["model"], "model_load_sec": info["model_load_sec"], "vram_stages": own,
            "stitch": stitch[n], "body_distortion_metrics": distortion})
        jobs.append(subprocess.Popen(
            [sys.executable, "scripts/verify.py", "--input", f"{D}/track_b_{n}.blend", "--textures", f"{D}/textures_{n}",
             "--mode", "full", "--out", f"{D}/verify_{n}", "--extra-metrics", f"{D}/stage_metrics_{n}.json",
             *(["--samples", str(a.samples)] if a.samples else [])], cwd=ROOT, env=ENV))
    if any([j.wait() for j in jobs]):
        sys.exit("/verify failed")
    if "compare" in todo:
        remote("mkdir -p tmp/compare/gate1")
        run(["rsync", "-a", "--delete", f"{GATE1_RENDERS}/", f"{HOST}:{REMOTE}/tmp/compare/gate1/"])
        for n in NAMES:
            run(["rsync", "-a", "--delete", f"{D}/verify_{n}", f"{HOST}:{REMOTE}/tmp/compare/"])
        remote(both(f"CUDA_VISIBLE_DEVICES= {PY} scripts/track_b/compare_views.py --name {n} --photo {image(n)} "
                    f"--verify tmp/compare/verify_{n} --gate1-renders tmp/compare/gate1" for n in NAMES))
        for n in NAMES:
            run(["rsync", "-a", "--exclude=renders", f"{HOST}:{REMOTE}/tmp/compare/verify_{n}", f"{D}/"])
    print(f"\nTrack B artifacts in {D} ({time.time() - t0:.0f} s). Artifacts only. No gate verdict.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
