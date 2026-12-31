#!/usr/bin/env python3
"""State of the H200 home, /tmp and the other projects, read only. Piped over ssh BEFORE the project folder exists; the folder is created last.
  ssh ... python3 -B - record < preflight.py     writes /home/higgs/trackc-compare-bench/outputs/preflight_baseline.json (once)
  ssh ... python3 -B - compare < preflight.py    prints what differs from it"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

H, R = "/home/higgs", "/home/higgs/trackc-compare-bench"
F = f"{R}/outputs/preflight_baseline.json"


def tree(root):
    n, size, newest = 0, 0, 0.0
    for d, _, fs in os.walk(root):
        for f in fs:
            s = os.lstat(os.path.join(d, f))
            n, size, newest = n + 1, size + s.st_size, max(newest, s.st_mtime)
    return {"files": n, "bytes": size, "newest_mtime": newest}


def state():
    dots = [".bashrc", ".profile", ".bash_logout", ".ssh/authorized_keys"]
    smi = lambda q: subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    return {"home_entries": sorted(set(os.listdir(H)) - {os.path.basename(R)}), "dotfile_sha256": {f: hashlib.sha256(open(f"{H}/{f}", "rb").read()).hexdigest() for f in dots if os.path.isfile(f"{H}/{f}")},
            "trees": {k: tree(f"{H}/{k}") for k in ("garment-tee-bench", "turntable-vton-bench", ".cache", ".nv") if os.path.isdir(f"{H}/{k}")},
            "own_in_tmp": sorted(f"{d}/{f}" for d in ("/tmp", "/var/tmp") for f in os.listdir(d) if os.lstat(f"{d}/{f}").st_uid == os.getuid()),
            "gpu_processes": smi("--query-compute-apps=pid,used_memory,process_name"), "gpu_memory_used": smi("--query-gpu=memory.used"), "disk_free_bytes": shutil.disk_usage(H).free}


now = state()
if sys.argv[1] == "record":
    if os.path.exists(F):
        raise SystemExit("baseline exists already, not overwritten")
    for d in ("outputs", "home", "tmp", "work"):
        os.makedirs(f"{R}/{d}")
    json.dump({"recorded_at": time.strftime("%F %T%z"), **now}, open(F, "w"), indent=1)
    print(json.dumps(now, indent=1))
else:
    old = json.load(open(F))
    print(json.dumps({"changed": {k: [old[k], v] for k, v in now.items() if old[k] != v and k != "disk_free_bytes"}, "disk_free_bytes": [old["disk_free_bytes"], now["disk_free_bytes"]]}, indent=1))
