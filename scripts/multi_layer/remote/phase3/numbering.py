#!/usr/bin/env python3
"""Once: vertex numbers of the web grids, rebuilt with the pattern code of Gate 2 and Gate 3 (that code opens the GPU). -> work/numbering_*.npz"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase25"), os.path.join(HERE, "..", "phase2"), os.path.join(HERE, "..")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402

import drape3 as d3  # noqa: E402
import jacket_pattern as jp  # noqa: E402
import tee_pattern as tp  # noqa: E402
import trouser_pattern as tr  # noqa: E402
from layers import SOURCES, WORK  # noqa: E402

os.makedirs(WORK, exist_ok=True)
b = d3.Bench3("outputs/multi_layer/gate1", f"{ml_guard.GB}/outputs/gate2/states")
f, k = b.meta["top"]["front"], b.meta["top"]["back"]
J = jp.build(b.form(), b.lm["joints"], 2)
H = jp.half_grid(J)
P = {"top": tp.build(1, f["hem_width"] / f["chest_width"], k["chest_width"] / f["chest_width"]), "bottom": tr.build(1), "jacket": H}
P["top_untucked"] = P["top"]
raw = np.load(f"{SOURCES['jacket'][1]}.npz")
assert all(np.array_equal(raw[f"grid_{n}"], a) for n, a in J["ids"].items()) and np.allclose(raw["form"], J["form"], atol=1e-9)
c = jp.canvas(J)
for n, p in P.items():
    np.savez(f"{WORK}/numbering_{n}.npz", **p["ids"])
np.savez(f"{WORK}/jacket_canvas.npz", canvas=c, rest_angles=b.jacket()[1].RB.numpy())
print("ok", {n: sum(a.size for a in p["ids"].values()) for n, p in P.items()}, "neckline", int((c > 0.98).sum()))
