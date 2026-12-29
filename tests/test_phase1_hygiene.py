#!/usr/bin/env python3
"""Input photos never stay on the server. Run on the H200: envs/prep/bin/python tests/test_phase1_hygiene.py [--out-json f]

Runs the real preprocess_garments.py (SAM 2 on the GPU) with failures forced mid-run, then SIGTERM, then normally.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "scripts", "garment", "remote", "phase1")
LOCK = os.path.join(ROOT, "scripts", "garment", "gpu_lock_h200.sh")
sys.path.insert(0, P1)
from hygiene import residuals, staged_job  # noqa: E402

results, failed = {}, []


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value, flush=True)
    failed.extend([] if ok else [name])


def run(root, *args, term_after_staging=False):
    """Returns exit code, most files seen in the staging folder, files left at the end, stderr tail."""
    with tempfile.TemporaryDirectory() as out:
        p = subprocess.Popen(["bash", LOCK, sys.executable, os.path.join(P1, "preprocess_garments.py"), "--out", out, "--only", "skirt_front", *args],
                             env={**os.environ, "GARMENT_STAGING_DIR": root}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        err = []
        t = threading.Thread(target=lambda: err.append(p.stderr.read()))
        t.start()
        seen = 0
        while p.poll() is None:
            seen = max(seen, residuals(root))
            if term_after_staging and seen:
                time.sleep(1)
                p.send_signal(signal.SIGTERM)
                term_after_staging = False
            time.sleep(0.02)
        t.join()
        return p.returncode, seen, residuals(root), err[0][-300:]


with tempfile.TemporaryDirectory() as root:
    for stage in ("segment", "delight"):
        code, seen, left, err = run(root, "--fail-at", stage)
        check(f"forced exception at {stage}: photo was staged, then deleted", code != 0 and "forced failure" in err and seen == 1 and left == 0 and not os.listdir(root),
              {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})
    code, seen, left, _ = run(root, term_after_staging=True)
    check("SIGTERM while running: deleted", code not in (0, None) and seen == 1 and left == 0, {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})
    code, seen, left, err = run(root)
    check("normal completion: deleted", code == 0 and seen == 1 and left == 0, {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})
    # SIGKILL cannot be caught: the next job removes folders whose process is gone.
    dead = os.path.join(root, "preprocess-000000-dead00-pid4194303")
    os.makedirs(dead)
    open(os.path.join(dead, "photo.png"), "w").close()
    with staged_job("next", root):
        left = residuals(root)
    check("leftovers of a killed job are swept by the next job", left == 0 and not os.path.exists(dead), {"temp_input_residuals": left})
real = residuals()
check("real staging folder is empty", real == 0, {"temp_input_residuals": real})

if "--out-json" in sys.argv:
    with open(sys.argv[sys.argv.index("--out-json") + 1], "w") as f:
        json.dump({"failed": failed, "checks": results}, f, indent=1)
print(f"{len(results) - len(failed)}/{len(results)} checks ok")
sys.exit(bool(failed))
