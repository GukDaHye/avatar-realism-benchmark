#!/usr/bin/env python3
"""CPU quick look at uv_bake.solid_sheet (half resolution, no simplification), for work on it without the GPU lock.
  CUDA_VISIBLE_DEVICES= python dev_solid.py <raw dir>/<garment> <blazer|shirt> out.glb"""
import json
import os
import sys
import time
import types

for m in ("cumesh", "cumesh.bvh", "flex_gemm", "flex_gemm.ops", "flex_gemm.ops.grid_sample"):
    sys.modules[m] = types.ModuleType(m)
sys.modules["flex_gemm.ops.grid_sample"].grid_sample_3d = None
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uv_bake as ub  # noqa: E402

torch.set_num_threads(12)
t = time.time()
ub.simplify = lambda v, f, target: (v, f)
v = torch.load(f"{sys.argv[1]}/ovoxel.pt", weights_only=True, map_location="cpu")["v"].float()
v = v[::max(1, len(v) // 3_500_000)]
if sys.argv[2] == "skirt":
    shift, side, rep, half = torch.zeros_like(v), np.zeros(len(v), int), None, float(np.ptp(v[:, 0].numpy())) / 2
else:
    view = json.load(open("/home/higgs/garment-bench/shared_inputs/gate1_garment/garment_meta.json"))["garments"][sys.argv[2]]["views"]["front"]
    half = view["torso_width_below_armpit"] / 2 * float(np.ptp(v[:, 2].numpy()))
    shift, side, rep = ub.separate_sleeves(v, half)
p, f, r = ub.solid_sheet(v + shift, side, half, 100_000, 400)
p = p.numpy()
trimesh.Trimesh(np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1), f.numpy(), process=False).export(sys.argv[3])
print(rep, r, round(time.time() - t, 1), "s")
