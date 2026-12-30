#!/usr/bin/env python3
"""Prove that envs/warp runs a kernel on the GPU. Run under gpu_lock_h200.sh: envs/warp/bin/python check_warp.py"""
import json
import sys

import ml_guard
import numpy as np
import warp as wp

wp.config.kernel_cache_dir = f"{ml_guard.GB}/cache/warp"
wp.init()


@wp.kernel
def twice(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


x = wp.array(np.arange(1000, dtype=np.float32), device="cuda:0")
y = wp.zeros_like(x)
wp.launch(twice, dim=1000, inputs=[x, y], device="cuda:0")
ok = bool(np.array_equal(y.numpy(), 2 * np.arange(1000)))
print(json.dumps({"warp": wp.config.version, "device": wp.get_device("cuda:0").name, "kernel_correct": ok}))
sys.exit(not ok)
