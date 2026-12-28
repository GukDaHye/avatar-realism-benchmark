#!/usr/bin/env python3
"""Run a command as a child process and log GPU memory while it runs.

  vram_monitor.py --out-json m.json [--label X] [--wait-below-mib N] -- <command> [args...]

peak_vram_mib is the WHOLE-GPU memory.used, as the gate requires. The machine is
shared, so memory attributed to this child's process tree and to foreign processes
is recorded too. Exits with the child's exit code (75: GPU stayed busy,
124: --timeout-sec reached).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

SMI = ["nvidia-smi", "--format=csv,noheader,nounits"]
GPU = os.environ.get("VRAM_MONITOR_GPU", "0")


def smi(query):
    out = subprocess.run(SMI + ["-i", GPU, query], capture_output=True, text=True, timeout=20)
    if out.returncode:
        raise RuntimeError("nvidia-smi failed: " + out.stdout + out.stderr)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def used_mib():
    return int(smi("--query-gpu=memory.used")[0])


def compute_apps():
    apps = {}
    for line in smi("--query-compute-apps=pid,used_memory,process_name"):
        pid, mem, name = [x.strip() for x in line.split(",", 2)]
        apps[int(pid)] = (int(mem) if mem.isdigit() else 0, name)
    return apps


def process_tree(root):
    parents = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    parents[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    tree, grew = {root}, True
    while grew:
        new = {p for p, pp in parents.items() if pp in tree and p not in tree}
        tree |= new
        grew = bool(new)
    return tree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--label", default="gpu_job")
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--settle-sec", type=float, default=1.0)
    ap.add_argument("--timeout-sec", type=float, default=0, help="kill the child after this long (0: never)")
    ap.add_argument("--wait-below-mib", type=int, default=0,
                    help="before launch, wait until GPU memory.used is below this (0: do not wait)")
    ap.add_argument("--wait-timeout-sec", type=float, default=1800)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("no command given")

    def write(data):
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(data, f, indent=2)

    t0 = time.time()
    calm = 0
    while a.wait_below_mib:
        used = used_mib()
        calm = calm + 1 if used < a.wait_below_mib else 0
        if calm >= 3:  # 3 consecutive readings, so a gap between two foreign jobs is less likely to fool us
            break
        if time.time() - t0 > a.wait_timeout_sec:
            write({"label": a.label, "command": cmd, "exit_code": 75, "peak_vram_mib": None, "peak_vram_gb": None,
                   "vram_under_15gb": None, "error": f"GPU still at {used} MiB after waiting {a.wait_timeout_sec}s",
                   "foreign_processes": {str(p): v for p, v in compute_apps().items()}})
            print(f"[vram_monitor] GPU busy ({used} MiB), giving up", file=sys.stderr)
            return 75
        if calm == 0 and int(time.time() - t0) % 30 < 2:
            print(f"[vram_monitor] waiting: GPU at {used} MiB", file=sys.stderr, flush=True)
        time.sleep(2)
    waited = time.time() - t0

    foreign_mib = lambda: sum(m for m, _ in compute_apps().values())
    baseline, foreign_before = used_mib(), foreign_mib()
    torch_json = os.path.abspath(a.out_json) + ".torch.json"
    if os.path.exists(torch_json):
        os.remove(torch_json)
    state = {"peak": baseline, "own": 0, "foreign": 0, "n": 0, "gap": 0.0, "err": 0, "names": {}}
    # TORCH_VRAM_STATS_JSON: torch jobs may write {"max_memory_allocated_mib": ...} there.
    child = subprocess.Popen(cmd, start_new_session=True, env={**os.environ, "TORCH_VRAM_STATS_JSON": torch_json})
    start = time.time()
    stop = threading.Event()

    def poll_total():
        last = time.time()
        while not stop.is_set():
            tick = time.time()
            try:
                state["peak"] = max(state["peak"], used_mib())
                state["n"] += 1
                state["gap"] = max(state["gap"], tick - last)
                last = tick
            except Exception:
                state["err"] += 1
            stop.wait(max(0.0, a.interval_ms / 1000 - (time.time() - tick)))

    def poll_apps():
        while not stop.is_set():
            try:
                tree, apps = process_tree(child.pid), compute_apps()
                state["own"] = max(state["own"], sum(m for p, (m, _) in apps.items() if p in tree))
                foreign = {p: v for p, v in apps.items() if p not in tree}
                state["foreign"] = max(state["foreign"], sum(m for m, _ in foreign.values()))
                state["names"].update({str(p): n for p, (_, n) in foreign.items()})
            except Exception:
                state["err"] += 1
            stop.wait(a.interval_ms / 1000)

    def kill_group(sig=signal.SIGTERM, *_):
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, kill_group)
    threads = [threading.Thread(target=f, daemon=True) for f in (poll_total, poll_apps)]
    for t in threads:
        t.start()
    timed_out = False
    try:
        code = child.wait(timeout=a.timeout_sec or None)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_group()
        child.wait()
        code = 124
    wall = time.time() - start
    stop.set()
    for t in threads:
        t.join()
    try:  # nothing from this job may outlive it on the GPU
        os.killpg(child.pid, signal.SIGKILL)
        leftovers = True
    except (ProcessLookupError, PermissionError):
        leftovers = False
    time.sleep(a.settle_sec)
    post, foreign_after = used_mib(), foreign_mib()

    peak_gb = state["peak"] / 1024
    result = {
        "label": a.label, "command": cmd, "exit_code": code, "timed_out": timed_out,
        "wall_time_sec": round(wall, 3), "waited_for_gpu_sec": round(waited, 1),
        "baseline_vram_mib": baseline, "peak_vram_mib": state["peak"], "peak_vram_gb": round(peak_gb, 3),
        "post_exit_vram_mib": post, "residual_vram_delta_mib": post - baseline,
        "residual_excluding_foreign_mib": (post - foreign_after) - (baseline - foreign_before),
        "vram_under_15gb": peak_gb < 15.0,
        "own_process_peak_mib": state["own"], "foreign_process_peak_mib": state["foreign"],
        "foreign_processes": state["names"], "leftover_children_killed": leftovers,
        "poll_interval_ms": a.interval_ms, "poll_samples": state["n"],
        "poll_max_gap_ms": round(state["gap"] * 1000), "poll_errors": state["err"],
        "gpu_lock_held": bool(os.environ.get("GPU_BENCH_LOCK_HELD")),
    }
    if os.path.exists(torch_json):
        with open(torch_json) as f:
            result["torch"] = json.load(f)
        os.remove(torch_json)
    write(result)
    print(f"[vram_monitor] {a.label}: exit={code} peak={state['peak']}MiB own={state['own']}MiB "
          f"baseline={baseline} post={post} wall={wall:.1f}s", file=sys.stderr)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
