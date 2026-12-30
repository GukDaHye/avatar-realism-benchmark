"""Garments as welded quad grids. numpy / scipy only.

A pattern is a dict: ids {piece: vertex index grid}, flat {piece: grid x 2, metres, X right and Y up as seen from OUTSIDE the garment},
sign {piece: +1 when (d/dcol x d/drow) points out of the garment}, n, size, grid. Optional: cells {piece: rows x cols x 4 x 2} with the
rest shape of every grid cell (corners 00, 01, 11, 10) where it differs from `flat`; folds [(vertex a, vertex b, angle)]
with pressed fold angles, positive = outward ridge. Pieces share vertices along the seams, so no seam can open. `flat` is also the UV layout.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline

smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))


def corners(x):
    return np.stack([x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]], 2)


def even_cells(cells, w=1.0):
    """Cells whose change of width is shared by both sides (w = 1) instead of shearing the whole row: cloth shaped by ease, darts or gathers."""
    c = cells.copy()
    c[..., 0] -= c[..., 0].mean(2, keepdims=True)
    e = c.copy()
    for a, b in ((0, 1), (3, 2)):
        half = (c[..., b, 0] - c[..., a, 0]) / 2
        e[..., a, 0], e[..., b, 0] = -half, half
    w = np.asarray(w, float)
    w = w.reshape(w.shape + (1,) * (4 - w.ndim))
    return w * e + (1 - w) * c


def add_quads(P):
    quads, piece = [], []
    for i, (name, a) in enumerate(P["ids"].items()):
        q = corners(a).reshape(-1, 4)
        quads.append(q if P["sign"][name] > 0 else q[:, ::-1])
        piece.append(np.full(len(q), i))
    P["quads"], P["piece"] = np.concatenate(quads), np.concatenate(piece)
    return P


def constraints(P):
    """(edges, rest length, is diagonal, triangles, number of welded edges). Seam edges take the mean of both pieces."""
    E, R, D, TR = [], [], [], []
    for name, a in P["ids"].items():
        c = P.get("cells", {}).get(name)
        c = corners(P["flat"][name]) if c is None else c
        i = corners(a)
        L = lambda p, q: np.linalg.norm(c[:, :, p] - c[:, :, q], axis=2)
        r, k = np.indices(i.shape[:2])
        odd = (r + k) % 2 == 1                                                               # alternating diagonal
        sides = [(i[:, :, 0], i[:, :, 1], L(0, 1), 0), (i[:, :, 3], i[:, :, 2], L(3, 2), 0), (i[:, :, 0], i[:, :, 3], L(0, 3), 0), (i[:, :, 1], i[:, :, 2], L(1, 2), 0),
                 (np.where(odd, i[:, :, 1], i[:, :, 0]), np.where(odd, i[:, :, 3], i[:, :, 2]), np.where(odd, L(1, 3), L(0, 2)), 1)]
        for u, v, l, d in sides:
            u, v, l = u.ravel(), v.ravel(), l.ravel()
            if name in P.get("eased", ()) and d == 0:                                        # sewn on stretched: the seam keeps the other piece's length
                keep = ~(np.isin(u, a[0]) & np.isin(v, a[0]))
                u, v, l = u[keep], v[keep], l[keep]
            E.append(np.stack([np.minimum(u, v), np.maximum(u, v)], 1)), R.append(l), D.append(np.full(len(l), d))
        t = np.where(odd[..., None, None], np.stack([i[:, :, [0, 1, 3]], i[:, :, [1, 2, 3]]], 2), np.stack([i[:, :, [0, 1, 2]], i[:, :, [0, 2, 3]]], 2)).reshape(-1, 3)
        TR.append(t if P["sign"][name] > 0 else t[:, ::-1])
    E, R, D = np.concatenate(E), np.concatenate(R), np.concatenate(D)
    e, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    return e, np.bincount(inv, R) / cnt, np.bincount(inv, D) / cnt > 0.5, np.concatenate(TR)


def upsample(P0, P1, X):
    """Shape on the grid of P1 (twice as fine) from the shape on P0."""
    Y, n = np.zeros((P1["n"], 3)), np.zeros(P1["n"])
    for name, a in P0["ids"].items():
        b, G = P1["ids"][name], X[a]
        u, v = np.linspace(0, 1, a.shape[0]), np.linspace(0, 1, a.shape[1])
        U, V = np.linspace(0, 1, b.shape[0]), np.linspace(0, 1, b.shape[1])
        H = np.stack([RectBivariateSpline(u, v, G[..., c], kx=min(3, a.shape[0] - 1), ky=min(3, a.shape[1] - 1), s=0)(U, V) for c in range(3)], -1)
        np.add.at(Y, b, H), np.add.at(n, b, 1)
    return Y / n[:, None]


def coarsen(P0, P1, X):
    """Every second vertex of the fine grid."""
    Y = np.zeros((P0["n"], X.shape[1]))
    for n, a in P0["ids"].items():
        Y[a] = X[P1["ids"][n][::2, ::2]]
    return Y


def vertex_normals(X, T):
    N = np.zeros_like(X)
    f = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], f)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-18)


def boundary_loops(T):
    nxt = {}
    edges = {(a, b) for t in T.tolist() for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    for a, b in edges:
        if (b, a) not in edges:
            nxt[a] = b
    loops = []
    while nxt:
        s = next(iter(nxt))
        loop, k = [s], nxt.pop(s)
        while k != s:
            loop.append(k)
            k = nxt.pop(k)
        loops.append(loop)
    return loops


def solid(X, T):
    """Closed volume of a worn garment: its outer surface with every opening capped. A cloth outside of it is outside of the garment AND of
    everything the garment encloses, so the side of a point is well defined although cloth is an open sheet."""
    V, F = [X], [T]
    for k, loop in enumerate(boundary_loops(T)):
        a = np.array(loop)
        V.append(X[a].mean(0, keepdims=True))
        F.append(np.stack([np.roll(a, -1), a, np.full(len(a), len(X) + k)], 1))
    return np.concatenate(V), np.concatenate(F)


def shell(X, N, h, T):
    """The cloth itself as a closed body: inner face X, outer face X + N h, rims closed. Unlike solid() the room inside the garment is outside of it."""
    n, V, F = len(X), np.concatenate([X + N * np.reshape(h, (-1, 1)), X]), [T, T[:, ::-1] + len(X)]
    for loop in boundary_loops(T):
        a = np.array(loop)
        b = np.roll(a, -1)
        F += [np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)]
    return V, np.concatenate(F)
