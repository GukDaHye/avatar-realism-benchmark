"""TRELLIS.2 O-Voxel tee -> front and back height maps, native colour maps and a sewn two-panel mesh. PyTorch + SciPy, Mode 1 data only.

The raw surface has millions of faces in stacked layers. A laid-out tee is a front and a back height field over one outline, so the
nearest and farthest surface seen from the front give one clean open shell: side, shoulder and sleeve seams are shared vertices,
and neck, cuffs and hem stay open by construction. Pattern coordinates (x, z in the photo plane) double as UVs: two large charts."""
import cv2
import numpy as np
import torch
from flex_gemm.ops.grid_sample import grid_sample_3d
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import Delaunay

from uv_bake import depth_map, fill_empty

PX = 2048  # pixels per TRELLIS unit cube


def load(path):
    d = torch.load(path, weights_only=True, map_location="cuda")
    v, f = d["v"].float(), d["f"].long()
    coords = torch.cat([torch.zeros_like(d["coords"][:, :1]), d["coords"]], -1).int()
    attr = lambda p: grid_sample_3d(d["attrs"].float() / 255, coords, shape=torch.Size(d["shape"]), grid=((p + 0.5) / d["voxel_size"]).reshape(1, -1, 3), mode="trilinear")[0]
    return v, f, attr, d["voxel_size"]


def views(v, f, attr, h):
    """Per side: y of the outermost surface, native RGB and roughness there. Row 0 = top, column = +X to the right for both sides."""
    xy = torch.stack([(v[:, 0] + 0.5) * PX, (0.5 - v[:, 2]) * PX], 1)
    out = {}
    for name, s in (("front", -1.0), ("back", 1.0)):
        z = depth_map(xy, v[:, 1] * s, f, PX)
        on = (z > -1e8).cpu().numpy()
        jj, ii = torch.nonzero(z > -1e8, as_tuple=True)
        p = torch.stack([(ii.float()) / PX - 0.5, z[jj, ii] * s, 0.5 - jj.float() / PX], 1)
        a = attr(p)
        for k in (0.4, 0.8, 1.2):  # no voxel exactly at the surface: look a little inside
            miss = a[:, :3].sum(1) == 0
            if not miss.any():
                break
            q = p[miss].clone()
            q[:, 1] -= s * k * h
            a[miss] = attr(q)
        y, col = np.zeros((PX, PX), np.float32), np.zeros((PX, PX, a.shape[1]), np.float32)
        y[on], col[on] = p[:, 1].cpu().numpy(), a.cpu().numpy()
        good = on & (col[..., :3].sum(2) > 0)
        out[name] = {"y": y, "col": fill_empty(col, good), "on": on, "no_colour_px": int((on & ~good).sum())}
    return out


def smooth(y, on, s):
    w = gaussian_filter(on.astype(np.float32), s)
    return gaussian_filter(np.where(on, y, 0), s) / np.maximum(w, 1e-4)


def resample(c, step):
    """Open polyline, evenly spaced, both ends kept."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    n = max(2, int(round(d[-1] / step)) + 1)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, c[:, k]) for k in range(2)], 1)


def mesh_panel(loop, step, seed=0):
    """Even triangles inside a closed boundary whose points stay fixed."""
    rng = np.random.default_rng(seed)
    lo, hi = loop.min(0), loop.max(0)
    gx, gz = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step * 0.866))
    gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * step / 2
    p = np.stack([gx.ravel(), gz.ravel()], 1)
    S = 1e5
    poly = np.round(loop * S).astype(np.int32).reshape(-1, 1, 2)
    dist = lambda q: np.array([cv2.pointPolygonTest(poly.astype(np.float32), (float(a * S), float(b * S)), True) for a, b in q]) / S
    p = p[dist(p) > 0.55 * step] + 0.0
    p += rng.normal(0, 0.02 * step, p.shape)
    n = len(loop)

    def tri(q):
        t = Delaunay(q).simplices
        c = q[t].mean(1)
        t = t[dist(c) > 1e-6]
        a = q[t]
        cr = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
        t, cr = t[np.abs(cr) > 1e-4 * step ** 2], cr[np.abs(cr) > 1e-4 * step ** 2]
        t[cr < 0] = t[cr < 0][:, ::-1]
        return t
    q = np.concatenate([loop, p])
    for _ in range(12):
        t = tri(q)
        s, c = np.zeros_like(q), np.zeros(len(q))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(s, t[:, i], q[t[:, j]]), np.add.at(c, t[:, i], 1)
            np.add.at(s, t[:, j], q[t[:, i]]), np.add.at(c, t[:, j], 1)
        q[n:] = 0.3 * q[n:] + 0.7 * s[n:] / np.maximum(c[n:], 1)[:, None]
    return q, tri(q)


def subdivide(p, f):
    """1 -> 4, midpoints. Old vertices keep their numbers. Returns positions, faces and the parents (n, 2) of every vertex."""
    e, inv = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_inverse=True)
    m = inv.reshape(-1, 3) + len(p)
    g = np.concatenate([np.c_[f[:, 0], m[:, 0], m[:, 2]], np.c_[f[:, 1], m[:, 1], m[:, 0]], np.c_[f[:, 2], m[:, 2], m[:, 1]], m])
    par = np.concatenate([np.repeat(np.arange(len(p))[:, None], 2, 1), e])
    return p[par].mean(1), g, par


def at(img, x, z):
    """Bilinear sample of a PX map at pattern coordinates."""
    return map_coordinates(img, [(0.5 - np.asarray(z)) * PX, (np.asarray(x) + 0.5) * PX], order=1, mode="nearest")
