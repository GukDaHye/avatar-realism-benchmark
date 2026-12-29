#!/usr/bin/env python3
"""Ranged, resumable download of the SwiftTailor v1.0.0 release parts, checked against the digests GitHub publishes.  fetch_parts.py <dir>"""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

REPO, CHUNK, CONN = "Qualcomm-AI-research/garment-gen", 64 << 20, 16  # 16 connections: the server link is shared with other jobs
d = sys.argv[1]
os.makedirs(d, exist_ok=True)
assets = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/tags/v1.0.0"))["assets"]
def whole(a):
    p = f"{d}/{a['name']}"
    return os.path.exists(p) and os.path.getsize(p) == a["size"] and "sha256:" + hashlib.sha256(open(p, "rb").read()).hexdigest() == a.get("digest")


assets = [a for a in assets if not whole(a)]
jobs = [(a["browser_download_url"], f"{d}/{a['name']}.{o // CHUNK:03d}", o, min(o + CHUNK, a["size"]) - 1) for a in assets for o in range(0, a["size"], CHUNK)]


def get(j):
    url, p, lo, hi = j
    if not (os.path.exists(p) and os.path.getsize(p) == hi - lo + 1):
        subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-r", f"{lo}-{hi}", "-o", p + ".tmp", url], check=True)
        assert os.path.getsize(p + ".tmp") == hi - lo + 1, p
        os.replace(p + ".tmp", p)


with cf.ThreadPoolExecutor(CONN) as ex:
    list(ex.map(get, jobs))
sums = {}
for a in assets:
    h, parts = hashlib.sha256(), sorted(p for _, p, _, _ in jobs if os.path.basename(p).startswith(a["name"] + "."))
    with open(f"{d}/{a['name']}", "wb") as out:
        for p in parts:
            b = open(p, "rb").read()
            h.update(b), out.write(b)
            os.remove(p)
    sums[a["name"]] = {"sha256": h.hexdigest(), "matches_github_digest": a.get("digest") == "sha256:" + h.hexdigest()}
    assert sums[a["name"]]["matches_github_digest"], a["name"]
if sums:
    json.dump(sums, open(f"{d}/parts_sha256.json", "w"), indent=1)
