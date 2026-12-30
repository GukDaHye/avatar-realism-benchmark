#!/usr/bin/env python3
"""/verify for the standalone files: a temporary copy is moved back to where the shirt was worn, then measured like any candidate.

  verify_worn.py --share <deliverable dir> --facts outputs/overfit_tee/standalone --mode mode1|mode2
"""
import argparse
import json
import os
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser()
for k in ("share", "facts", "mode"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
name = {"mode2": "overfit_tee_standalone", "mode1": "overfit_tee_standalone_mode1_ref"}[a.mode]
with open(f"{a.share}/{name}.glb", "rb") as f:
    b = f.read()
n = struct.unpack("<I", b[12:16])[0]
g, rest = json.loads(b[20:20 + n]), b[20 + n:]
with open(f"{a.facts}/{a.mode}.build.json") as f:
    g["nodes"][0]["translation"] = json.load(f)["removed_offset_m"]
j = json.dumps(g, separators=(",", ":")).encode()
j += b" " * (-len(j) % 4)
worn = f"{a.facts}/{a.mode}.worn.glb"
with open(worn, "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, 20 + len(j) + len(rest)) + struct.pack("<II", len(j), 0x4E4F534A) + j + rest)
c = f"{ROOT}/outputs/overfit_tee/track_c/{a.mode}"
sys.exit(subprocess.call([sys.executable, f"{ROOT}/scripts/overfit_tee/verify_tee.py", "--garment", f"{c}/track_c_{a.mode}.blend", "--web-glb", worn, "--name", f"standalone_{a.mode}", "--track", "Track C standalone",
                          "--mode", a.mode, "--out", f"{a.facts}/verify_{a.mode}", "--extra-metrics", f"{c}/extra.json"]))
