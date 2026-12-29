#!/usr/bin/env python3
"""phase1/fit_garment.py, unchanged, without its rim trimming. Same arguments.

trim_rims + smooth_rims repair the ragged edges of scan-like meshes. Sewn pattern edges are already smooth curves after denoise_obj.py, and there
the two steps cut teeth into them (99th percentile of the turn per rim vertex: 8 degrees before, 86 after).
"""
import os
import runpy
import sys

import bpy  # noqa: F401  first

P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1")
sys.path[:0] = [P1, os.path.join(P1, "..")]
import mesh_ops  # noqa: E402

mesh_ops.trim_rims = lambda m, inset: None
mesh_ops.smooth_rims = lambda m, *a, **k: 0.0
sys.argv[0] = os.path.join(P1, "fit_garment.py")
runpy.run_path(sys.argv[0], run_name="__main__")
