#!/usr/bin/env python3
"""Compare the frozen Track A files with specs/track_c/track_a_baseline_index.json. Read only; exit 1 on any difference."""
import hashlib
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def check():
    files = json.load(open(os.path.join(ROOT, "specs/track_c/track_a_baseline_index.json")))["files"]
    bad = []
    for f, want in files.items():
        with open(os.path.join(ROOT, f), "rb") as fh:
            b = fh.read()
        if len(b) != want["bytes"] or hashlib.sha256(b).hexdigest() != want["sha256"]:
            bad.append(f)
    return {"files_checked": len(files), "changed": bad}


if __name__ == "__main__":
    r = check()
    print("track A baseline:", r)
    raise SystemExit(bool(r["changed"]))
