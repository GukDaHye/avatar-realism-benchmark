#!/usr/bin/env python3
"""Vertices that headless Chrome displayed (web/<method>/positions_*.bin, all 24 frames) against the poses computed from the same files. envs/warp python.
  -> work/browser_check.json, and work/file_{al,bl}_<name>.npz for measure.py (what = a_live, b_live, a_untucked_live)"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402

import glb as gl  # noqa: E402

J = json.load(open(f"{ly.OUT}/web/r3f_dynamic.json"))["methods"]
out = {}
for method, d in J.items():
    a = method[5]
    for tag, counts in d["dumped"].items():
        D = np.fromfile(f"{ly.OUT}/web/{method}/positions_{tag}.bin", "<f4").reshape(24, -1, 3) @ gl.YUP
        assert D.shape[1] == sum(counts.values())
        o = 0
        for n, c in counts.items():
            f = "jacket_fit" if n == "jacket" and tag == "untucked" else n
            z = np.load(f"{ly.WORK}/file_{a}_{f}.npz")
            v = D[:, o:o + c]
            o += c
            e = np.linalg.norm(v - z["v"], axis=2) * 1000
            out.setdefault(method, {})[f"{tag}: {n}"] = dict(p50_mm=round(float(np.median(e)), 4), p99_mm=round(float(np.percentile(e, 99)), 4), max_mm=round(float(e.max()), 3), worst_frame=int(e.max(1).argmax()))
            if method != "arch_a_baked":
                np.savez(f"{ly.WORK}/file_{a}l_{f}.npz", v=v.astype(np.float32), t=z["t"])
json.dump(out, open(f"{ly.WORK}/browser_check.json", "w"), indent=1)
print(json.dumps(out, indent=0))
