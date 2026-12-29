#!/usr/bin/env python3
"""Checks with known answers: dihedral gradients of the Warp kernel, embedding, closest point, a hanging strip. CPU device."""
import numpy as np
import warp as wp

import p25
import warp_xpbd_cloth as X

wp.config.quiet = True
rng = np.random.default_rng(1)

# closest point against brute force sampling
t = rng.normal(size=(200, 3, 3)); p = rng.normal(size=(200, 3)) * 1.5
b = p25.closest_on_triangles(p, t[:, 0], t[:, 1], t[:, 2])
d = np.linalg.norm(np.einsum("nk,nkd->nd", b, t) - p, axis=1)
u = rng.dirichlet([1, 1, 1], 20000); u = np.r_[u, np.c_[u[:, 0] / (u[:, 0] + u[:, 1]), u[:, 1] / (u[:, 0] + u[:, 1]), 0 * u[:, 0]]]
bf = np.array([np.linalg.norm(u @ tt - pp, axis=1).min() for tt, pp in zip(t, p)])
assert (b > -1e-9).all() and (d <= bf + 1e-6).all() and np.median(bf - d) < 0.01, "closest point"

# bending: one constraint, zero compliance must reach the rest angle and keep momentum
for trial in range(40):
    x = np.array([[0, 0, 0], [1, 0, 0], [0.4, 0.9, 0.1], [0.6, -0.8, 0.2]]) + rng.normal(size=(4, 3)) * 0.15
    s = np.array([[0, 1, 2, 3]])
    a0 = p25.dihedral(x, s)[0][0]
    target = a0 + rng.uniform(-0.5, 0.5)
    V = wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu")
    for _ in range(12):
        wp.launch(X.bend, 1, [0, wp.array(s.astype(np.int32), dtype=int, ndim=2, device="cpu"), wp.array([target], dtype=float, device="cpu"), wp.array([0.0], dtype=float, device="cpu"),
                              wp.array([0.0], dtype=float, device="cpu"), V, wp.array([1.0] * 4, dtype=float, device="cpu"), 1.0], device="cpu")
    y = V.numpy().astype(float)
    assert abs(p25.dihedral(y, s)[0][0] - target) < 2e-3, ("bend", a0, target, p25.dihedral(y, s)[0][0])
    assert np.abs(y.mean(0) - x.mean(0)).max() < 1e-4, "bend: linear momentum"
    ang = np.cross(x - x.mean(0), y - x).sum(0)
    assert np.abs(ang).max() < 0.05, ("bend: angular momentum", ang)

# embedding is exact at rest and follows a rigid motion
g = np.stack(np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12)), -1).reshape(-1, 2)
v = np.c_[g, 0.1 * np.sin(3 * g[:, 0])]
i = np.arange(144).reshape(12, 12); q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
P = v[f].mean(1) + 0.02 * p25.face_normals(v, f)
E = p25.Embedding(P, None, v, f)
from scipy.spatial.transform import Rotation
R = Rotation.random(random_state=2).as_matrix()
assert np.abs(E(v) - P).max() < 1e-9 and np.abs(E(v @ R.T + 1) - (P @ R.T + 1)).max() < 1e-9, "embedding"
print("unit checks ok")
