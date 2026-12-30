#!/usr/bin/env python3
"""Run a command and record GPU memory: whole GPU, and only the processes of /home/higgs/multi-layer-bench.

  vram_monitor_ml.py --out-json m.json [--label X] [--timeout-sec N] -- <command> [args...]
  vram_monitor_ml.py --snapshot                 print what is on the GPU now, split into own and foreign

Another project may use the GPU at the same time. A process is ours when its cwd, executable or an argument lies in our
root, or when it descends from the command. residual_vram_own_mib is what OUR processes still hold after exit.
The command may write {"cold_start_sec": .., "warm_infer_sec": ..} to $ML_STATS_JSON. GB = MiB / 1024.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "remote"))
from vram_monitor import compute_apps, process_tree, used_mib  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_guard  # noqa: E402,F401

ROOT = "/home/higgs/multi-layer-bench"


def belongs(cwd, exe, argv, root=ROOT):
    """cwd and executable decide first: a foreign process that merely mentions our path in an argument stays foreign."""
    inside = lambda p: p == root or p.startswith(root + "/")
    if inside(cwd) or inside(exe):
        return True
    home = os.path.dirname(root)
    other = any(p.startswith(home + "/") and not inside(p) for p in (cwd, exe))
    return not other and any(inside(a.split("=", 1)[-1]) for a in argv)


def is_own(pid, root=ROOT):
    def link(n):
        try:
            return os.readlink(f"/proc/{pid}/{n}")
        except OSError:
            return ""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().decode(errors="replace").split("\0")
    except OSError:
        return False
    return belongs(link("cwd"), link("exe"), argv, root)


def split(tree=()):
    own, foreign = {}, {}
    for pid, (mib, name) in compute_apps().items():
        (own if pid in tree or is_own(pid) else foreign)[pid] = (mib, name)
    return own, foreign


total = lambda d: sum(m for m, _ in d.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-json")
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--label", default="gpu_job")
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--timeout-sec", type=float, default=0)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.snapshot:
        own, foreign = split()
        print(json.dumps({"gpu_used_mib": used_mib(), "own_mib": total(own), "own_pids": sorted(own), "foreign_mib": total(foreign), "foreign_processes": len(foreign)}))
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or not a.out_json:
        ap.error("--out-json and a command are required")
    out = os.path.abspath(a.out_json)
    stats_path = out + ".stats.json"
    if os.path.exists(stats_path):
        os.remove(stats_path)
    base, (own0, foreign0) = used_mib(), split()
    st = {"gpu": base, "own": 0, "foreign": total(foreign0), "n": 0, "err": 0}
    child = subprocess.Popen(cmd, start_new_session=True, env={**os.environ, "ML_STATS_JSON": stats_path})
    t0, stop = time.time(), threading.Event()

    def poll():
        while not stop.is_set():
            tick = time.time()
            try:
                own, foreign = split(process_tree(child.pid))
                st["gpu"], st["own"], st["foreign"] = max(st["gpu"], used_mib()), max(st["own"], total(own)), max(st["foreign"], total(foreign))
                st["n"] += 1
            except Exception:
                st["err"] += 1
            stop.wait(max(0.0, a.interval_ms / 1000 - (time.time() - tick)))

    def kill(*_):
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, kill)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    timed_out = False
    try:
        code = child.wait(timeout=a.timeout_sec or None)
    except subprocess.TimeoutExpired:
        timed_out, code = True, 124
        kill()
        child.wait()
    wall = time.time() - t0
    stop.set()
    th.join()
    try:  # nothing of this job may outlive it
        os.killpg(child.pid, signal.SIGKILL)
        leftovers = True
    except (ProcessLookupError, PermissionError):
        leftovers = False
    time.sleep(1.0)
    own, foreign = split()
    r = {"label": a.label, "exit_code": code, "timed_out": timed_out, "wall_time_sec": round(wall, 2),
         "peak_vram_own_mib": st["own"], "peak_vram_own_gb": round(st["own"] / 1024, 3), "peak_vram_gpu_mib": st["gpu"], "peak_vram_gpu_gb": round(st["gpu"] / 1024, 3),
         "residual_vram_own_mib": total(own), "residual_own_pids": sorted(own), "own_before_mib": total(own0),
         "foreign_peak_mib": st["foreign"], "foreign_after_mib": total(foreign), "foreign_active": bool(st["foreign"]),
         "gpu_before_mib": base, "gpu_after_mib": used_mib(), "leftover_children_killed": leftovers, "poll_samples": st["n"], "poll_errors": st["err"],
         "gpu_lock_held": bool(os.environ.get("GPU_ML_LOCK_HELD")), "cold_start_sec": None, "warm_infer_sec": None}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            s = json.load(f)
        os.remove(stats_path)
        r["cold_start_sec"], r["warm_infer_sec"] = s.pop("cold_start_sec", None), s.pop("warm_infer_sec", None)
        r["child_stats"] = s
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(r, f, indent=2)
    print(f"[vram] {a.label}: exit={code} own={st['own']}MiB gpu={st['gpu']}MiB residual_own={r['residual_vram_own_mib']}MiB foreign={st['foreign']}MiB wall={wall:.1f}s", file=sys.stderr)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
