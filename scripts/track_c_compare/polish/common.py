"""Paths and the unchanged Part 4 pipeline modules, imported before anything else. Conversion path: numpy, scipy, Pillow, Warp only."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.join(HERE, "..", "ml")
sys.path[:0] = [HERE, ML, os.path.join(ML, "phase2"), os.path.join(ML, "phase25")]
import ml_guard  # noqa: E402  stops when HOME lies outside the project folder

GB = ml_guard.GB
assert GB.endswith("trackc-polish-bench")
GATE1, STATES, OUT = f"{GB}/tmp/inputs/gate1", f"{GB}/outputs/states", f"{GB}/outputs/build"
for _d in (STATES, OUT):
    os.makedirs(_d, exist_ok=True)
