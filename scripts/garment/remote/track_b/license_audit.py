#!/usr/bin/env python3
"""Licenses of every installed package plus the hand-checked models, code and data of Track B.  Run with envs/track_b python:  license_audit.py out.json

on_path: imported by the inference process (list written by infer_swifttailor.py), not only installed.
"""
import importlib.metadata as md
import json
import re
import sys

# Checked by hand on 2026-12-29 at the URL given.
CORE = json.load(open(sys.argv[2]))
loaded = set(json.load(open(sys.argv[3]))) if len(sys.argv) > 3 else set()
# From the file lists: packages_distributions() of Python 3.10 misses every package without top_level.txt (libigl, orjson, ...).
used = set()
for d in md.distributions():
    names = set((d.read_text("top_level.txt") or "").split()) | {str(f).split("/")[0].split(".")[0] for f in d.files or [] if str(f).endswith((".py", ".so"))}
    if names & loaded:
        used.add(d.metadata["Name"].lower())


def lic(d):
    m = d.metadata
    t = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License")]
    s = m.get("License-Expression") or "; ".join(t) or (m.get("License") or "").strip().split("\n")[0][:80]
    return s or None


rows = []
for d in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
    n, s = d.metadata["Name"], lic(d)
    copyleft = bool(s and re.search(r"\bGPL|General Public|LGPL|Lesser|MPL|Mozilla", s))
    rows.append({"name": n, "version": d.version, "license": s, "on_path": n.lower() in used, "copyleft": copyleft,
                 "proprietary_nvidia": n.startswith("nvidia-") and "NVIDIA" in (s or "")})
json.dump({"track": "B", "checked_on": "2026-12-29", "models_code_and_data": CORE, "packages": rows,
           "summary": {"packages": len(rows), "on_path": sum(r["on_path"] for r in rows), "no_license_metadata": [r["name"] for r in rows if not r["license"]],
                       "copyleft_on_path": [f"{r['name']} ({r['license']})" for r in rows if r["copyleft"] and r["on_path"]],
                       "copyleft_installed_only": [f"{r['name']} ({r['license']})" for r in rows if r["copyleft"] and not r["on_path"]]}}, open(sys.argv[1], "w"), indent=1)
print(json.dumps(json.load(open(sys.argv[1]))["summary"], indent=1))
