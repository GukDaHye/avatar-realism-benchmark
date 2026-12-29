"""O-Voxel mesh -> clean, UV-unwrapped mesh with PBR maps, without non-commercial code.

Same steps as o_voxel.postprocess.to_glb, with three replacements:
  narrow-band dual contouring        -> `solid_sheet`: filled volume, its outside, then neck, hem and cuffs opened again
  nvdiffrast rasterize + interpolate -> `rasterize_uv`, plain PyTorch
  cumesh.cuBVH                       -> KD-tree + tangent plane. cuBVH (CuMesh/third_party/cubvh) contains code under NVIDIA's
                                        non-commercial instant-ngp licence, although CuMesh itself is MIT."""
import cumesh
import cv2
import numpy as np
import torch
from flex_gemm.ops.grid_sample import grid_sample_3d
from scipy.spatial import cKDTree


def covered(t, f, size, chunk=30_000_000):
    """Yields (pixel index, face, barycentrics) of every pixel centre inside a 2D triangle. t: (F, 3, 2) in pixel units."""
    lo = t.amin(1).ceil().clamp(0, size - 1).long()
    hi = t.amax(1).floor().clamp(0, size - 1).long()
    wh = (hi - lo + 1).clamp(min=0)
    n = wh[:, 0] * wh[:, 1]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    use = torch.nonzero((n > 0) & (det.abs() > 1e-12)).ravel()
    part = (n[use].cumsum(0) - 1) // chunk
    for k in range(int(part[-1]) + 1 if len(use) else 0):
        i = use[part == k]
        c = n[i]
        r = torch.repeat_interleave(torch.arange(len(i), device=t.device), c)
        o = torch.arange(len(r), device=t.device) - (c.cumsum(0) - c)[r]
        i = i[r]
        x, y = lo[i, 0] + o % wh[i, 0], lo[i, 1] + o // wh[i, 0]
        d = torch.stack([x, y], 1).float() - t[i, 0]
        b1 = (d[:, 0] * e2[i, 1] - d[:, 1] * e2[i, 0]) / det[i]
        b2 = (e1[i, 0] * d[:, 1] - e1[i, 1] * d[:, 0]) / det[i]
        ok = (b1 >= -1e-5) & (b2 >= -1e-5) & (b1 + b2 <= 1 + 1e-5)
        yield (y * size + x)[ok], i[ok], torch.stack([1 - b1 - b2, b1, b2], 1)[ok]


def rasterize_uv(uv, f, size):
    """Face id (-1 = empty) and barycentrics per texel, row 0 = v 0 (as nvdiffrast). UV charts do not overlap, so no depth test."""
    fid = torch.full((size * size,), -1, dtype=torch.int32, device=uv.device)
    bary = torch.zeros((size * size, 3), device=uv.device)
    for p, i, b in covered(uv[f.long()] * size - 0.5, f, size):
        fid[p], bary[p] = i.int(), b
    return fid.view(size, size), bary.view(size, size, 3)


def depth_map(xy, z, f, size):
    """Largest z per pixel (camera at +z). xy in pixels."""
    out = torch.full((size * size,), -1e9, device=xy.device)
    f = f.long()
    for p, i, b in covered(xy[f], f, size):
        out.scatter_reduce_(0, p, (z[f[i]] * b).sum(1), "amax")
    return out.view(size, size)


def fill_empty(img, mask):
    """Every empty texel takes its nearest filled texel: no dark seams between charts."""
    _, lab = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    src = np.zeros(lab.max() + 1, np.int64)
    src[lab[mask]] = np.flatnonzero(mask)
    return img.reshape(-1, img.shape[2])[src[lab]]


def distance_volume(points, h):
    """Distance to a point cloud that is denser than h, in cells, cut off at 4 cells. Returns volume (x, y, z) and its origin."""
    lo = points.amin(0) - 5 * h
    n = ((points.amax(0) + 5 * h - lo) / h).ceil().long()
    d2 = torch.full((int(n.prod()),), 16.0, device=points.device)
    k = 3
    off = torch.stack(torch.meshgrid(*[torch.arange(-k, k + 1, device=points.device)] * 3, indexing="ij"), -1).view(-1, 3)
    off = off[(off ** 2).sum(1) <= (k + 1) ** 2]
    g = (points - lo) / h
    c = g.round().long()
    for o in off:
        q = c + o
        d2.scatter_reduce_(0, (q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], ((q - g) ** 2).sum(1), "amin")
    d = d2.sqrt().view(1, 1, *n.tolist())
    w = torch.tensor([0.25, 0.5, 0.25], device=points.device)
    for a in range(3):
        sh, pad = [1, 1, 1, 1, 1], [0, 0, 0]
        sh[2 + a], pad[a] = 3, 1
        d = torch.nn.functional.conv3d(d, w.view(sh), padding=pad)
    return d[0, 0], lo


def depth_pair(q, mid, top, grid, n, m):
    """Nearest and farthest y per pixel of the front view (rows down from the top, columns x). Small gaps between points are closed."""
    row, col = np.clip(np.round((top - q[:, 2]) * grid).astype(int), 0, n - 1), np.round((q[:, 0] - mid) * grid).astype(int) + m
    yf, yb = np.full((n, 2 * m + 1), np.inf, np.float32), np.full((n, 2 * m + 1), -np.inf, np.float32)
    np.minimum.at(yf, (row, col), q[:, 1]), np.maximum.at(yb, (row, col), q[:, 1])
    have = np.isfinite(yf)
    on = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    yf, yb = np.moveaxis(fill_empty(np.dstack([yf, yb]), have), 2, 0)
    return yf, yb, on


def separate_sleeves(p, torso_half, grid=512):
    """Sleeves that hang against the torso are swung outwards below the armpit (a shear that starts at zero), so that both can be fitted.

    p: points (Z up). torso_half: half torso width below the armpit from the photo. Returns the shift of every point, sleeve label per point, facts."""
    q = p.cpu().numpy()
    top, H = q[:, 2].max(), np.ptp(q[:, 2])
    mid, za = (q[:, 0].max() + q[:, 0].min()) / 2, top - 0.36 * H
    n, m = int(np.ceil(H * grid)) + 1, int(np.ceil(np.ptp(q[:, 0]) / 2 * grid)) + 3
    yf, yb, on = depth_pair(q, mid, top, grid, n, m)
    T = cv2.GaussianBlur(np.where(on, yb - yf, 0).astype(np.float32), (0, 0), 1.0) * on
    ref = max(np.quantile(T[T > 0], 0.9), 1e-6)
    shift, label, rep = np.zeros_like(q), np.zeros(len(q), int), {}
    r0 = int((top - za) * grid)
    for side in (1, -1):
        c0, c1 = int(0.8 * torso_half * grid), min(int(1.2 * torso_half * grid), m - 1)
        x_ = np.arange(c0, c1)
        cost = T[r0:, m + side * x_] / ref + 10.0 * (x_ / grid / torso_half - 1) ** 2
        # Cheapest path from the armpit down, at most one column per row.
        acc, back = cost.copy(), np.zeros(cost.shape, int)
        for i in range(1, len(cost)):
            prev = np.stack([np.r_[np.inf, acc[i - 1, :-1]] + 0.02, acc[i - 1], np.r_[acc[i - 1, 1:], np.inf] + 0.02])
            k = prev.argmin(0)
            back[i], acc[i] = k - 1, cost[i] + prev[k, np.arange(prev.shape[1])]
        path = np.empty(len(cost), int)
        path[-1] = acc[-1].argmin()
        for i in range(len(cost) - 1, 0, -1):
            path[i - 1] = path[i] + back[i, path[i]]
        xc = np.convolve(np.pad(path + c0, 12, mode="edge"), np.ones(25) / 25, "valid") / grid
        zr = top - np.arange(r0, n) / grid
        sl = (q[:, 2] < za) & ((q[:, 0] - mid) * side > np.interp(q[:, 2], zr[::-1], xc[::-1]))
        shift[sl, 0], label[sl] = side * 0.25 * (za - q[sl, 2]), side
        rep["left" if side > 0 else "right"] = {"cut_half_width": [round(float(v), 3) for v in np.quantile(xc, [0, 0.5, 1])]}
    return torch.from_numpy(shift.astype(np.float32)).to(p.device), label, rep


def solid_sheet(p, label, torso_half, target, cells=512):
    """One clean outer surface of a garment with sleeves. p: points in the separated pose, label: 0 torso, +1 / -1 sleeve.

    The distance shell alone has the holes of the raw surface (no cloth where a sleeve touched the torso). So the space between the front and
    the back depth map of every part is filled: the outside of shell + filling is closed by construction. Then the filling is taken away
    again where a garment is open: neck, front opening, hem, vent and cuffs."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from skimage.measure import marching_cubes
    h = 1.0 / cells
    r = 1.5 * h
    vol, lo = distance_volume(p, h)
    q, org = p.cpu().numpy(), lo.cpu().numpy()
    top, H, mid = q[:, 2].max(), np.ptp(q[:, 2]), (q[:, 0].max() + q[:, 0].min()) / 2
    sleeves = [k for k in (1, -1) if (label == k).any()]
    za = top - 0.36 * H if sleeves else np.inf
    n, m = int(np.ceil(H / h)) + 2, int(np.ceil(np.ptp(q[:, 0]) / 2 / h)) + 3
    zr, xc = top - np.arange(n) * h, mid + (np.arange(2 * m + 1) - m) * h
    occ = torch.zeros_like(vol)
    Y = (torch.arange(vol.shape[1], device=vol.device) * h + org[1])[None, :, None]
    gx, gz = np.round((xc - org[0]) / h).astype(int), np.round((zr - org[2]) / h).astype(int)
    maps, patched = {}, 0
    blur = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
    for part in [0] + sleeves:
        yf, yb, on = depth_pair(q[label == part], mid, top, 1 / h, n, m)
        T = np.where(on, yb - yf, 0)
        # A hole in the front (or back) cloth away from the centre: take the depth of its surroundings.
        near = cv2.dilate(T.astype(np.float32), np.ones((31, 31), np.uint8))
        inner = cv2.erode(on.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        hole = (T < 0.3 * near) & inner & ((np.abs(xc - mid) > 0.6 * torso_half)[None] | (part != 0)) & (zr > (q[label == part][:, 2].min() + 0.1 * H))[:, None]
        if hole.any():
            w = (on & ~cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.float32)
            wide = blur(w, 8) + 1e-4 * blur(w, 30) + 1e-9
            rf, rb = ((blur(y * w, 8) + 1e-4 * blur(y * w, 30)) / wide for y in (yf, yb))
            front = hole & (yf - rf > rb - yb)
            yf, yb = np.where(front, rf, yf), np.where(hole & ~front, rb, yb)
            patched += int(hole.sum())
        maps[part] = yf, yb, on, hole
        a, b, o = (torch.from_numpy(np.ascontiguousarray(x.T)).to(vol.device) for x in (yf.astype(np.float32), yb.astype(np.float32), on))
        box = (Y >= a[:, None]) & (Y <= b[:, None]) & o[:, None]
        ix, iz = torch.from_numpy(gx).to(vol.device), torch.from_numpy(gz).to(vol.device)
        ok_x, ok_z = (ix >= 0) & (ix < vol.shape[0]), (iz >= 0) & (iz < vol.shape[2])
        sub = occ[ix[ok_x]]
        sub[:, :, iz[ok_z]] = torch.maximum(sub[:, :, iz[ok_z]], box[ok_x][:, :, ok_z].float())
        occ[ix[ok_x]] = sub
    k = torch.tensor([0.061, 0.245, 0.388, 0.245, 0.061], device=vol.device)
    occ = occ[None, None]
    for ax in range(3):
        sh, pad = [1, 1, 1, 1, 1], [0, 0, 0]
        sh[2 + ax], pad[ax] = 5, 2
        occ = torch.nn.functional.conv3d(occ, k.view(sh), padding=pad)
    g = torch.minimum(vol - r / h, (0.5 - occ[0, 0]) * 4).cpu().numpy()
    v, f, _, _ = marching_cubes(np.pad(g, 1, constant_values=2.0), 0.0, allow_degenerate=False)
    v = torch.from_numpy((v - 1).copy()).float().to(p.device) * h + lo
    f = torch.from_numpy(f.astype(np.int64)).to(p.device)
    # Filled hollows inside the garment are separate surfaces: keep the largest one.
    shell_faces = len(f)
    v, f = simplify(v, f, int(target * 1.25))
    V, F = v.cpu().numpy(), f.cpu().numpy()
    link = lambda e, num: connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (num, num)), directed=False)[1]
    lab = link(F[:, [0, 1, 1, 2]].reshape(-1, 2), len(V))[F[:, 0]]
    F = F[lab == np.bincount(lab).argmax()]
    t = V[F]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cr, axis=1)
    fn, c = cr / np.maximum(area, 1e-20)[:, None], t.mean(1)
    tree = cKDTree(q[::2], balanced_tree=False, compact_nodes=False)
    dist, near = tree.query(c, workers=16)
    part = label[::2][near]
    far = dist > 2.1 * h  # filling, not cloth
    keep = ~far
    iz, ix = np.clip(np.round((top - c[:, 2]) / h).astype(int), 0, n - 1), np.clip(np.round((c[:, 0] - mid) / h).astype(int) + m, 0, 2 * m)
    ax = np.abs(c[:, 0] - mid)
    side = (part == 0) & (((ax > 0.38 * torso_half) & (c[:, 2] > za)) | ((ax > 0.6 * torso_half) & (np.abs(fn[:, 0]) > 0.5)))
    lid = far & (part == 0) & (c[:, 2] > top - 0.08 * H) & (fn[:, 2] > 0.35)  # neck or waist
    side &= ~lid
    patch, cuff = np.zeros(len(F), bool), np.zeros(len(F), bool)
    for k_ in sleeves:
        s = q[label == k_]
        lo_, hi_ = np.quantile(s[:, 2], 0.05), np.quantile(s[:, 2], 0.9)
        d = s[s[:, 2] < lo_].mean(0) - s[s[:, 2] > hi_].mean(0)
        d /= np.linalg.norm(d)
        end = np.quantile(s @ d, 0.999)
        cuff |= (part == k_) & (c @ d > end - 0.08 * H) & (fn @ d > 0.4) & far
        side |= (part == k_) & ~cuff
    for k_, (_, _, _, hole) in maps.items():
        patch |= (part == k_) & hole[iz, ix]
    keep |= far & (side | patch)
    # Where only one layer is hit by the view ray (through the neck, front opening or vent), the wall that faces the middle is the inside.
    yf, yb, on, _ = maps[0]
    core = on & (np.abs(xc - mid) < 0.6 * torso_half)[None]
    T = np.where(core, yb - yf, np.nan)
    rows = np.flatnonzero(core.any(1) & (zr < top - 0.15 * H))
    with np.errstate(all="ignore"):
        tr, mr = np.nanquantile(T[rows], 0.8, axis=1), (np.nanquantile(np.where(core, yf, np.nan)[rows], 0.15, axis=1) + np.nanquantile(np.where(core, yb, np.nan)[rows], 0.85, axis=1)) / 2
    good = tr > 0.7 * np.median(tr)  # not where only a longer back is left below the front hem
    tr, mr = (np.interp(np.arange(n), rows[good], blur(x[good][:, None], 6)[:, 0]) for x in (tr, mr))
    flat = bool(sleeves) and np.median(tr) < 0.12 * H
    single = core & (np.nan_to_num(T) < 0.35 * tr[:, None])
    if flat:  # the shoulder seams of a flat garment are thin as well
        single &= ~((np.abs(xc - mid)[None] > np.where(zr > top - 0.07 * H, 0.5, 0.32)[:, None] * torso_half) & (zr > top - 0.2 * H)[:, None])  # the collar is wider than the neck
    # An opening reaches the outline. Elsewhere front and back of a flat garment only lie on each other.
    ids = cv2.connectedComponents((single | ~on).astype(np.uint8), connectivity=8)[1]
    single &= np.isin(ids, np.unique(ids[~on]))
    ids = cv2.connectedComponents(single.astype(np.uint8), connectivity=8)[1]
    off = np.where(single, (yf + yb) / 2 - mr[:, None], 0)  # one decision per opening
    back = (np.bincount(ids.ravel(), off.ravel()) > 0)[ids]
    hit = single[iz, ix] & (part == 0)
    inside = hit & np.where(back[iz, ix], fn[:, 1] < -0.15, fn[:, 1] > 0.15)
    # Hem of front and back: in a flat garment they lie so close that shell and filling bridge them.
    low = q[label == 0][:, 2].min() + 0.2 * H
    line = cv2.dilate((~on | single).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hem = (part == 0) & (c[:, 2] < low) & (((fn[:, 2] < -0.45) & line[iz, ix]) | (far & ~side))
    neck = (part == 0) & (c[:, 2] > top - 0.06 * H) & (ax < 0.35 * torso_half) & (fn[:, 2] > 0.45) & line[iz, ix] & flat
    keep &= ~inside & ~hem & ~neck
    opening = cuff | hem | neck | lid | (inside & (c[:, 2] < low))
    # Small islands take the label of their surroundings.
    ed = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    fc = np.repeat(np.arange(len(F)), 3)
    o = np.lexsort((ed[:, 1], ed[:, 0]))
    ed, fc = ed[o], fc[o]
    same = (ed[1:] == ed[:-1]).all(1)
    nb = np.c_[fc[:-1][same], fc[1:][same]]
    for _ in range(3):
        lab = link(nb[keep[nb[:, 0]] == keep[nb[:, 1]]], len(F))
        a = np.bincount(lab, area)
        keep ^= (a[lab] < 0.002 * area.sum()) & ~opening  # these may be small
    lab = link(nb[keep[nb].all(1)], len(F))
    a = np.bincount(lab, area * keep)
    keep &= a[lab] > 0.02 * area.sum()
    v, f = torch.from_numpy(V).to(p.device), torch.from_numpy(F).to(p.device)
    vd = torch.from_numpy(tree.query(V, workers=16)[0].astype(np.float32)).to(p.device)
    v = v - r * ((2.6 * h - vd) / h).clamp(0, 1)[:, None] * vertex_normals(v, f)
    v, f = compact(v, f[torch.from_numpy(keep).to(f.device)])
    return v, f, {"method": "filled solid", "grid_cells": cells, "shell_faces": shell_faces, "sheet_faces": len(f), "area_share_closed_by_filling": round(float(area[far & keep].sum() / area[keep].sum()), 4),
                  "hole_pixels_patched": patched, "photographed_flat": bool(flat)}


def simplify(v, f, target):
    m = cumesh.CuMesh()
    m.init(v, f.int())
    m.simplify(target)
    m.remove_duplicate_faces()
    m.repair_non_manifold_edges()
    v, f = m.read()
    return v, f.long()


def compact(v, f):
    u, inv = torch.unique(f, return_inverse=True)
    return v[u], inv.view(-1, 3)


def lscm(p, f):
    """Least squares conformal map of one open piece (Levy 2002), scaled to its real area."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    p = p.astype(np.float64)
    a, b = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    la = np.maximum(np.linalg.norm(a, axis=1), 1e-9)
    x2 = (a * b).sum(1) / la
    h = np.maximum(np.linalg.norm(np.cross(a, b), axis=1) / la, 1e-3 * la)  # slivers get a small height
    z = np.stack([np.zeros(len(f)), la, x2 + 1j * h], 1)
    w = (np.roll(z, -2, 1) - np.roll(z, -1, 1)) / np.sqrt(la * h)[:, None]
    M = coo_matrix((w.ravel(), (np.repeat(np.arange(len(f)), 3), f.ravel())), (len(f), len(p))).tocsc()
    ax = np.linalg.svd(p[::max(1, len(p) // 2000)] - p.mean(0), full_matrices=False)[2][0]
    pins = np.array([(p @ ax).argmin(), (p @ ax).argmax()])
    free = np.setdiff1d(np.arange(len(p)), pins)
    up = np.array([0, np.linalg.norm(p[pins[1]] - p[pins[0]])], complex)
    A = M[:, free]
    u = np.zeros(len(p), complex)
    u[pins] = up
    u[free] = splu((A.conj().T @ A).tocsc()).solve(-(A.conj().T @ (M[:, pins] @ up)))
    t = u[f]
    area = np.abs(((t[:, 1] - t[:, 0]).conj() * (t[:, 2] - t[:, 0])).imag).sum()
    u *= np.sqrt((la * h).sum() / max(area, 1e-20))
    return np.c_[u.real, u.imag]


def pack(charts, pad):
    """Shelf packing into the unit square. charts: list of (n, 2) arrays in the same length unit."""
    for i, c in enumerate(charts):
        q = c - c.mean(0)
        r = np.linalg.svd(q, full_matrices=False)[2] if len(q) > 2 else np.eye(2)
        if np.linalg.det(r) < 0:
            r[1] *= -1
        q = q @ r.T  # longest side horizontal
        charts[i] = q - q.min(0)
    size = np.array([c.max(0) for c in charts])
    order = np.argsort(-size[:, 1])
    side = np.sqrt((size[:, 0] * size[:, 1]).sum())
    while True:
        gap, x, y, row, pos = pad * side, 0.0, 0.0, 0.0, {}
        for i in order:
            if x and x + size[i, 0] + gap > side:
                x, y, row = 0.0, y + row, 0.0
            pos[i] = (x + gap / 2, y + gap / 2)
            x, row = x + size[i, 0] + gap, max(row, size[i, 1] + gap)
        if y + row <= side and size[:, 0].max() + gap <= side:
            return [(c + pos[i]) / side for i, c in enumerate(charts)]
        side *= 1.02


def unwrap(v, f, rounds=60):
    """Few large charts like pattern pieces: front, back and both sides of torso and sleeves, found and flattened on a smoothed copy.
    CuMesh clustering and xatlas give 1,500 to 5,000 small charts on wrinkled cloth, and the later web decimation tears the texture along every seam."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f = f.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    deg = torch.bincount(e.reshape(-1), minlength=len(v)).clamp(min=1)[:, None]

    def smooth(x, n):
        for _ in range(n):
            x = 0.4 * x + 0.6 * torch.zeros_like(x).index_add_(0, e[:, 0], x[e[:, 1]]).index_add_(0, e[:, 1], x[e[:, 0]]) / deg
        return x
    s = smooth(v.clone(), rounds)
    n = smooth(vertex_normals(s, f), 3 * rounds)
    D = torch.tensor([[0, -1, 0], [0, 1, 0], [0.8, 0, 0], [-0.8, 0, 0]], device=v.device, dtype=v.dtype)
    side = (n[f].mean(1) @ D.T).argmax(1).cpu().numpy()
    F = f.cpu().numpy()
    ed = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    fc = np.repeat(np.arange(len(F)), 3)
    o = np.lexsort((ed[:, 1], ed[:, 0]))
    ed, fc = ed[o], fc[o]
    same = (ed[1:] == ed[:-1]).all(1)
    nb = np.c_[fc[:-1][same], fc[1:][same]]

    def parts():
        k = nb[side[nb[:, 0]] == side[nb[:, 1]]]
        return connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (len(F), len(F))), directed=False)[1]
    for _ in range(12):  # small pieces join their neighbours
        lab = parts()
        small = (np.bincount(lab) < 1500)[lab]
        x = np.r_[nb[small[nb[:, 0]] & ~small[nb[:, 1]]], nb[small[nb[:, 1]] & ~small[nb[:, 0]]][:, ::-1]]
        if not len(x):
            break
        vote = np.zeros((lab.max() + 1, 4))
        np.add.at(vote, (lab[x[:, 0]], side[x[:, 1]]), 1)
        go = small & (vote[lab].sum(1) > 0)
        side[go] = vote[lab[go]].argmax(1)
    lab, S = parts(), s.cpu().numpy()
    V, FF, U, c = [], np.empty_like(F), [], 0
    for k in range(lab.max() + 1):
        used, inv = np.unique(F[lab == k], return_inverse=True)
        FF[lab == k] = inv.reshape(-1, 3) + c
        V.append(used), U.append(lscm(S[used], inv.reshape(-1, 3)))
        c += len(used)
    uv = np.concatenate(pack(U, 0.004)).astype(np.float32)
    return v[torch.from_numpy(np.concatenate(V)).to(v.device)], torch.from_numpy(FF.astype(np.int32)).cuda(), torch.from_numpy(uv).cuda(), len(U)


def vertex_normals(v, f):
    c = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = torch.zeros_like(v)
    for k in range(3):
        n.index_add_(0, f[:, k], c)
    return torch.nn.functional.normalize(n, dim=1)


def nearest(points, p):
    i = cKDTree(points.cpu().numpy(), balanced_tree=False, compact_nodes=False).query(p.cpu().numpy(), workers=16)[1]
    return torch.from_numpy(i).cuda()


def sample(mesh, v0, f0, p, shift=None):
    """PBR attributes on the full-resolution surface next to p: p is moved onto the tangent plane of its nearest full-resolution vertex.
    shift: how far separate_sleeves moved every full-resolution vertex; attributes are read at the original place."""
    f0 = f0.long()
    n0 = vertex_normals(v0, f0)
    i = nearest(v0 if shift is None else v0 + shift, p)
    p = p if shift is None else p - shift[i]
    q = p - ((p - v0[i]) * n0[i]).sum(1, keepdim=True) * n0[i]
    lo, c = torch.tensor([-0.5] * 3, device="cuda"), torch.cat([torch.zeros_like(mesh.coords[:, :1]), mesh.coords], -1)
    at = lambda x: grid_sample_3d(mesh.attrs, c, shape=mesh.voxel_shape, grid=((x - lo) / mesh.voxel_size).reshape(1, -1, 3), mode="trilinear")[0]
    out = torch.cat([at(x) for x in q.split(4_000_000)])
    miss = (out.abs().sum(1) == 0) | ((q - v0[i]).norm(dim=1) > 4 * mesh.voxel_size)  # added wall, or no voxel there: take the vertex itself
    if miss.any():
        out[miss] = at(v0[i[miss]])
    return out


def bake(mesh, v0, f0, v, f, uv, size, shift=None):
    fid, bary = rasterize_uv(uv, f, size)
    mask = fid >= 0
    p = (v[f[fid[mask].long()].long()] * bary[mask].unsqueeze(-1)).sum(1)
    a = sample(mesh, v0, f0, p, shift).float().clamp(0, 1)
    img = np.zeros((size, size, a.shape[1]), np.uint8)
    k = mask.cpu().numpy()
    img[k] = (a * 255).round().byte().cpu().numpy()
    return fill_empty(img, k), k


# --- agreement with the input photo -----------------------------------------------------------------------------------
def rgb2lab(x):
    return cv2.cvtColor(np.float32(x).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]


def facing_scores(mesh, v, f, rgba, shift=None, grid=128):
    """TRELLIS.2 does not always put the photographed side at the front. Correlation of colour and of relief shading with the photo, for the front (0) and the back (180) view."""
    n = vertex_normals(v, f)
    c = sample(mesh, mesh.vertices, mesh.faces, v, shift)[:, mesh.layout["base_color"]].cpu().numpy()
    L = rgb2lab(np.clip(c, 0, 1))[:, 0]
    ys, xs = np.where(rgba[..., 3] > 127)
    im = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    w = max(8, round(grid * im.shape[1] / im.shape[0]))
    pl = cv2.cvtColor(np.float32(im[..., :3]) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    a = (im[..., 3] > 127).astype(np.float32)
    small = lambda x: cv2.resize(x, (w, grid), interpolation=cv2.INTER_AREA)
    pw = small(a)
    photo = small(pl * a) / np.maximum(pw, 1e-3)
    mask = cv2.erode((pw > 0.95).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def band(x, m):
        g = lambda s: cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
        return g(1.2) - g(8)
    pb = band(photo.astype(np.float32), (pw > 0.5).astype(np.float32))
    p, out = v.cpu().numpy(), {}
    lo, hi = p.min(0), p.max(0)
    for name, sg in (("0", 1), ("180", -1)):
        xy = torch.stack([(v[:, 0] * sg - min(lo[0] * sg, hi[0] * sg)) / (hi[0] - lo[0]) * (w - 1), (hi[2] - v[:, 2]) / (hi[2] - lo[2]) * (grid - 1)], 1)
        z = -v[:, 1] * sg
        k = 4
        d = depth_map(xy * k, z, f, grid * k)
        q = (xy * k).round().long().clamp(min=0)
        see = (z > d[q[:, 1].clamp(max=grid * k - 1), q[:, 0].clamp(max=grid * k - 1)] - 0.01).cpu().numpy() & ((-n[:, 1] * sg).cpu().numpy() > 0.1)
        g = xy.round().long().cpu().numpy()
        cnt, r = np.zeros((grid, w), np.float32), []
        np.add.at(cnt, (g[see, 1], g[see, 0]), 1)
        for val in (L, n[:, 2].cpu().numpy() * 10):
            s = np.zeros((grid, w), np.float32)
            np.add.at(s, (g[see, 1], g[see, 0]), val[see])
            m = (cnt > 0).astype(np.float32)
            b = band(s / np.maximum(cnt, 1), m)
            ok = mask & (cnt > 0)
            r.append(float(np.corrcoef(b[ok], pb[ok])[0, 1]))
        out[name] = {"colour": round(r[0], 3), "relief": round(r[1], 3)}
    return out


def match_colour(base, mask, front, rgba):
    """One global Lab shift: the median of the front of the atlas moves to the median of the de-lit photo. Detail and contrast stay the model's."""
    photo = np.median(rgb2lab(rgba[rgba[..., 3] > 250][:, :3] / 255.0), 0)
    lab = cv2.cvtColor(np.float32(base) / 255, cv2.COLOR_RGB2LAB)
    native = np.median(lab[front][::7], 0)
    out = np.clip(cv2.cvtColor(np.float32(lab + (photo - native)), cv2.COLOR_LAB2RGB) * 255, 0, 255).round().astype(np.uint8)
    return out, {"photo_lab": photo.round(2).tolist(), "native_lab": native.round(2).tolist(), "native_minus_photo": (native - photo).round(2).tolist(), "native_delta_e76": round(float(np.linalg.norm(native - photo)), 2)}
