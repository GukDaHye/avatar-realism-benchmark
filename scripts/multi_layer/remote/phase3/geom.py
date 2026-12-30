"""The few geometry functions that rin-23's RWT code calls through `import igl`, without libigl.

The PyPI libigl wheel ships igl/copyleft/cgal (GPL), so it must not be installed. Closest points and winding numbers use the mesh
queries of Warp on the CPU (Apache-2.0); cotangent and mass matrix are numpy / scipy. Names and conventions follow libigl.
"""
import importlib
import sys
import types

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix, diags

MASSMATRIX_TYPE_VORONOI = 1
wp.config.quiet = True


@wp.kernel
def _closest(mesh: wp.uint64, p: wp.array(dtype=wp.vec3d), o: wp.vec3d, face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2)):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, wp.vec3(p[i] - o), 1.0e3)
    face[i] = q.face
    uv[i] = wp.vec2(q.u, q.v)


@wp.kernel
def _winding(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=int)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, p[i], 1.0, 2.0, 0.5)
    out[i] = wp.where(q.sign < 0.0, 1, 0)


def _mesh(V, F, winding=False):
    return wp.Mesh(points=wp.array(np.asarray(V, np.float32), dtype=wp.vec3, device="cpu"), indices=wp.array(np.asarray(F, np.int32).ravel(), dtype=int, device="cpu"), support_winding_number=winding)


def point_mesh_squared_distance(P, V, F):
    """Exact closest points: Warp picks the face in float32, the point on it is recomputed in float64."""
    m, n = _mesh(V, F), len(P)
    f, uv = wp.zeros(n, dtype=int, device="cpu"), wp.zeros(n, dtype=wp.vec2, device="cpu")
    wp.launch(_closest, n, [m.id, wp.array(np.asarray(P, float), dtype=wp.vec3d, device="cpu"), wp.vec3d(0.0, 0.0, 0.0)], [f, uv], device="cpu")
    f, uv = f.numpy().copy(), uv.numpy().astype(float)
    b = np.c_[uv, 1 - uv.sum(1)]
    C = np.einsum("nk,nkd->nd", b, V[F[f]])
    return ((P - C) ** 2).sum(1), f, C


def inside(P, V, F):
    """Winding number above one half."""
    m, o = _mesh(V, F, True), wp.zeros(len(P), dtype=int, device="cpu")
    wp.launch(_winding, len(P), [m.id, wp.array(np.asarray(P, np.float32), dtype=wp.vec3, device="cpu")], [o], device="cpu")
    return o.numpy() > 0


def barycentric_coordinates_tri(P, A, B, C):
    u, v, w = B - A, C - A, P - A
    d = lambda x, y: (x * y).sum(1)
    uu, uv, vv, wu, wv = d(u, u), d(u, v), d(v, v), d(w, u), d(w, v)
    q = np.maximum(uu * vv - uv * uv, 1e-300)
    s, t = (vv * wu - uv * wv) / q, (uu * wv - uv * wu) / q
    return np.stack([1 - s - t, s, t], 1)


def _corners(V, F):
    """Squared edge lengths opposite to each corner, double areas, cotangents."""
    l2 = np.stack([((V[F[:, (k + 1) % 3]] - V[F[:, (k + 2) % 3]]) ** 2).sum(1) for k in range(3)], 1)
    A2 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return l2, A2, (l2.sum(1, keepdims=True) - 2 * l2) / (2 * A2[:, None])


def cotmatrix(V, F):
    _, _, cot = _corners(V, F)
    i, j = np.concatenate([F[:, 1], F[:, 2], F[:, 0]]), np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    L = coo_matrix((np.r_[1, 1].repeat(len(i)) * np.tile(cot.T.ravel() / 2, 2), (np.r_[i, j], np.r_[j, i])), (len(V), len(V))).tocsr()
    return (L - diags(np.asarray(L.sum(1)).ravel())).tocsc()


def massmatrix(V, F, kind=MASSMATRIX_TYPE_VORONOI):
    """Mixed Voronoi areas (Meyer et al. 2003)."""
    l2, A2, cot = _corners(V, F)
    a = np.stack([(l2[:, (k + 1) % 3] * cot[:, (k + 1) % 3] + l2[:, (k + 2) % 3] * cot[:, (k + 2) % 3]) / 8 for k in range(3)], 1)
    obt = cot < 0
    bad = obt.any(1)
    a[bad] = np.where(obt[bad], A2[bad, None] / 4, A2[bad, None] / 8)
    return diags(np.bincount(F.ravel(), a.ravel(), len(V))).tocsc()


def adjacency_list(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.r_[e, e[:, ::-1]], axis=0)
    return [x.tolist() for x in np.split(e[:, 1], np.cumsum(np.bincount(e[:, 0], minlength=int(F.max()) + 1))[:-1])]


def load_rwt(folder):
    """rin-23's utils.py, unmodified, with this module in place of `igl`."""
    m = types.ModuleType("igl")
    for k in ("point_mesh_squared_distance", "barycentric_coordinates_tri", "cotmatrix", "massmatrix", "adjacency_list", "MASSMATRIX_TYPE_VORONOI"):
        setattr(m, k, globals()[k])
    old = sys.modules.get("igl")
    sys.modules["igl"] = m
    sys.path.insert(0, folder)
    try:
        return importlib.import_module("utils")
    finally:
        sys.path.remove(folder)
        sys.modules.pop("igl") if old is None else sys.modules.__setitem__("igl", old)
