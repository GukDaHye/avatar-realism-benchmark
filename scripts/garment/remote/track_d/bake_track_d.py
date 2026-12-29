#!/usr/bin/env python3
"""Textures for the SAM 3D Objects meshes. CPU, envs/track_d.

  bake_track_d.py skin  --garment blazer --raw blazer_raw.npz --inputs <gate1_garment> --out dir
      outer skin of the dense mesh, reduced: <garment>_skin.npz. Then split_flat.py separates the sleeves: <garment>_split.npz
  bake_track_d.py atlas --garment blazer --skin blazer_skin.npz --split blazer_split.npz --out dir
      2048 px atlas from the vertex colours, then opened from flat-lay to worn depth: <garment>_mode1.glb + <garment>_atlas.npz
      (the atlas file keeps the flat positions, which match the photos)
  bake_track_d.py back --garment blazer --atlas blazer_atlas.npz --axes <mode 1 fit report> --inputs <gate1_garment> --out dir
      same mesh, back-facing texels from the de-lit back photo: <garment>_mode2.glb + <garment>_mode2_bake.json

SAM 3D Objects takes one image, so Mode 2 changes the texture only, never the geometry.
Its meshes are closed solids of the garment as photographed: about 10 % as deep as high, with inner walls. fit_garment.py expects a tube of
cloth, so both are corrected here (outer_skin, open_flat) and the shared fitting engine stays the same for all tracks.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import open3d as o3d
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

SIZE, FACES = 2048, 80_000  # below the working density of fit_garment.py, so the atlas is not decimated there before fitting
smooth = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def raster(uv, f):
    """Texel -> face id and barycentric weights (numpy; texel centres)."""
    p = uv[f] * SIZE - 0.5
    lo = np.clip(np.ceil(p.min(1)), 0, SIZE - 1).astype(int)
    hi = np.clip(np.floor(p.max(1)), 0, SIZE - 1).astype(int)
    n = np.maximum(hi - lo + 1, 0)
    face, bary = np.full((SIZE, SIZE), -1, np.int32), np.zeros((SIZE, SIZE, 3), np.float32)
    count = n[:, 0] * n[:, 1]
    for part in np.array_split(np.arange(len(f)), 8):
        i = np.repeat(part, count[part])
        k = np.arange(len(i)) - np.repeat(np.cumsum(count[part]) - count[part], count[part])
        x, y = lo[i, 0] + k % n[i, 0], lo[i, 1] + k // n[i, 0]
        a, b, c = p[i, 0], p[i, 1], p[i, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        w1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / det
        w2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / det
        ok = (w1 >= -1e-4) & (w2 >= -1e-4) & (w1 + w2 <= 1 + 1e-4)
        face[y[ok], x[ok]] = i[ok]
        bary[y[ok], x[ok]] = np.c_[1 - w1 - w2, w1, w2][ok]
    return face, bary


def pad(img, have):
    """Colours outside the islands = nearest island texel, so that no background bleeds in."""
    i = distance_transform_edt(~have, return_distances=False, return_indices=True)
    return img[i[0], i[1]]


def save_glb(path, v, f, uv, img):
    """v is Z up (-Y or any front); the file is Y up. img row 0 = v 0 of our raster, glTF row 0 = top."""
    from PIL import Image
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))  # raster row = v * SIZE, glTF: v down = row down
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=im, roughnessFactor=0.85, metallicFactor=0.0)
    # trimesh flips v on export (its UV origin is bottom left), hence 1 - v here.
    vis = trimesh.visual.TextureVisuals(uv=np.c_[uv[:, 0], 1 - uv[:, 1]], material=mat)
    trimesh.Trimesh(v[:, [0, 2, 1]] * [1, 1, -1], f, visual=vis, process=False).export(path)


def rays(scene, o, d):
    return scene.cast_rays(o3d.core.Tensor(np.concatenate([o, np.broadcast_to(d, o.shape)], 1).astype(np.float32)), nthreads=8)["t_hit"].numpy()


def raycaster(v, f):
    s = o3d.t.geometry.RaycastingScene(nthreads=8)
    s.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    return s


def adjacency(n, e):
    w = np.ones(len(e))
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()


def face_pairs(f):
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    face = np.repeat(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, face = e[o], face[o]
    same = (e[1:] == e[:-1]).all(1)
    return np.c_[face[:-1][same], face[1:][same]]


def cotan(v, f):
    """Cotangent Laplacian and vertex areas. Unlike a plain neighbour average it leaves linear fields alone on irregular triangles."""
    n, I, J, W = len(v), [], [], []
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    for k in range(3):
        i, j, o = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        a, b = v[i] - v[o], v[j] - v[o]
        w = np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-15), 0.0, 20) / 2 + 1e-6
        I += [i, j]; J += [j, i]; W += [w, w]
    A = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr()
    return diags(np.asarray(A.sum(1)).ravel()) - A, np.maximum(np.bincount(f.ravel(), np.repeat(area / 3, 3), n), 1e-3 * area.mean())


def outer_skin(v, f, inner_png, mask_png, caps_top=False):
    """Faces that see the outside. Lining seen through a neck or front opening also sees it: there the inner mask of the photo decides."""
    H = np.ptp(v[:, 2])
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.maximum(2 * area, 1e-18)[:, None]
    c = v[f].mean(1)
    scene = raycaster(v, f)
    i = np.arange(96) + 0.5  # even directions: with random ones some normals have none inside the cone and good cloth is dropped
    ph, cz = np.pi * (1 + 5 ** 0.5) * i, 1 - 2 * i / 96
    d = np.c_[np.cos(ph) * np.sqrt(1 - cz ** 2), np.sin(ph) * np.sqrt(1 - cz ** 2), cz]
    esc, tot = np.zeros((2, len(f))), np.zeros((2, len(f)))
    for q in d:
        k = n @ q
        s = k > 0.05
        out = ~np.isfinite(rays(scene, c[s] + n[s] * 2e-4 * H, q))
        for j, w in enumerate((k[s], np.where(k[s] > 0.75, 1.0, 0.0))):  # whole half space, cone of 41 degrees
            esc[j, s] += w * out
            tot[j, s] += w
    esc = esc / np.maximum(tot, 1e-9)
    nb = face_pairs(f)
    G = adjacency(len(f), nb)
    deg = np.maximum(np.asarray(G.sum(1)).ravel(), 1)
    for _ in range(15):
        esc = 0.5 * esc + 0.5 * (G @ esc.T).T / deg
    # Lining near the hem sees out sideways, but straight ahead it always faces the opposite wall.
    keep = (esc[0] > 0.22) & ((np.abs(n[:, 1]) < 0.5) | (esc[1] > 0.35))
    seen_inside = 0
    # Back lining seen past the front edges: from the front only one layer of cloth is left there.
    mid = np.flatnonzero((n[:, 1] < -0.75) & (np.abs(c[:, 0] - (v[:, 0].min() + v[:, 0].max()) / 2) < 0.2 * H))
    o = c[mid] + [0, 2e-4 * H, 0]
    first = rays(scene, o, np.array([0, 1.0, 0]))
    more = rays(scene, o + np.where(np.isfinite(first), first + 1e-3 * H, 0)[:, None] * [0, 1.0, 0], np.array([0, 1.0, 0]))
    keep[mid[(first < 0.022 * H) & ~np.isfinite(more)]] = False
    inner = cv2.imread(inner_png, cv2.IMREAD_GRAYSCALE)
    if inner is not None and (inner > 127).any():
        ys, xs = np.where(cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE) > 127)
        r = ys.min() + (v[:, 2].max() - c[:, 2]) / H * np.ptp(ys)
        q = xs.min() + (c[:, 0] - v[:, 0].min()) / np.ptp(v[:, 0]) * np.ptp(xs)
        im = cv2.morphologyEx(inner, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)) > 127
        hit = im[np.clip(r, 0, im.shape[0] - 1).astype(int), np.clip(q, 0, im.shape[1] - 1).astype(int)]
        lining = hit & (n[:, 1] < 0.2) & ~np.isfinite(rays(scene, c + n * 2e-4 * H + [0, -2e-4 * H, 0], np.array([0, -1.0, 0])))
        seen_inside = float(area[lining & keep].sum() / area.sum())
        keep &= ~lining
    # The solids are closed at hem and waistband: these caps go, otherwise they become a tent when the garment is opened.
    t = (c[:, 2] - v[:, 2].min()) / H
    below = (n[:, 2] < -0.6) & (t < 0.12) & ~np.isfinite(rays(scene, c + n * 2e-4 * H, np.array([0, 0, -1.0])))
    above = (n[:, 2] > 0.6) & (t > 0.93) & ~np.isfinite(rays(scene, c + n * 2e-4 * H, np.array([0, 0, 1.0]))) if caps_top else np.zeros(len(f), bool)
    # An inner layer that hangs out under the hem or cuff: straight above it is the cap of the outer layer.
    side_n = n * [1, 1, 0]
    side_n /= np.maximum(np.linalg.norm(side_n, axis=1, keepdims=True), 1e-9)
    low = np.flatnonzero((t < 0.12) & ~below)
    hit = scene.cast_rays(o3d.core.Tensor(np.c_[c[low] + side_n[low] * 0.004 * H, np.tile([0, 0, 1.0], (len(low), 1))].astype(np.float32)))
    dist, tri = hit["t_hit"].numpy(), hit["primitive_ids"].numpy().astype(np.int64)
    ok = np.flatnonzero(dist < 0.08 * H)
    ok = ok[below[tri[ok]]]
    keep[low[ok]] = False
    keep &= ~(below | above)
    for _ in range(2):  # islands take the label of their surroundings, kept or dropped
        lab = connected_components(adjacency(len(f), nb[keep[nb[:, 0]] == keep[nb[:, 1]]]), directed=False)[1]
        keep ^= np.bincount(lab, area)[lab] < 0.004 * area.sum()
    return keep, {"outer_area_fraction": round(float(area[keep].sum() / area.sum()), 3), "lining_removed_by_photo_mask": round(seen_inside, 4)}


def open_flat(v, f, label, za, skirt):
    """Flat-lay -> worn: front and back move apart by a half ellipse per height section. Relief and folds keep their size, x and z stay."""
    lo, H = v.min(0), np.ptp(v[:, 2])
    x0 = (v[:, 0].min() + v[:, 0].max()) / 2
    x, z = v[:, 0] - x0, (v[:, 2] - lo[2]) / H
    L, M = cotan(v, f)
    # Side: +1 back, -1 front, from what each outline view sees; a smooth field in between.
    scene, eps = raycaster(v, f), 1e-3 * H
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    free = lambda s: ~np.isfinite(rays(scene, v + n * eps + [0, s * eps, 0], np.array([0, s * 1.0, 0]))) & (s * n[:, 1] > 0.5)
    side = free(1).astype(float) - free(-1)
    w = np.abs(side)
    side = np.clip(splu((diags(M * (w + 1e-5)) + (0.010 * H) ** 2 * L).tocsc()).solve(M * w * side) * 1.6, -1, 1)
    # Half width of the torso per height. label: 0 torso, +1 / -1 sleeve, valid below the armpit height za.
    g = np.linspace(0, 1, 101)
    body = label == 0
    at = lambda t: np.quantile(np.abs(x[body & (np.abs(z - t) < 0.012)]), 0.995) if (body & (np.abs(z - t) < 0.012)).sum() > 8 else np.nan
    half = np.array([at(t) for t in g])
    half = np.interp(g, g[np.isfinite(half)], half[np.isfinite(half)])
    if skirt:
        ratio, rise = 0.68, np.ones(len(v))
    else:
        wt = float(np.interp(za - 0.02, g, half))
        half[g > za - 0.02] = np.minimum(half[g > za - 0.02], wt)
        neck = float(np.abs(x[z > 0.985]).max())
        ratio = 0.62
        # Depth fades to nothing at the shoulder line; under the collar it keeps the depth of a neck.
        bins = np.linspace(0, wt, 40)
        zt = np.array([z[np.abs(np.abs(x) - b) < 0.02 * H].max() for b in bins])
        zt = np.where(bins < neck, 1.12, zt)
        rise = np.sqrt(np.clip((np.interp(np.abs(x), bins, gaussian_filter1d(zt, 1.5)) - z) / 0.24, 0, 1)) * (body | (z > za - 0.02))
    half = gaussian_filter1d(half, 2.0, mode="nearest")
    hw = np.interp(z, g, half)
    yb, yf = v[side > 0.7][:, 1], v[side < -0.7][:, 1]
    now = max((np.median(yb) - np.median(yf)) / 2, 0)
    push = np.maximum(ratio * hw - now, 0) * np.sqrt(np.clip(1 - (x / np.maximum(hw, 1e-6)) ** 2, 0, 1)) * rise * side
    if (~body).any():
        # Sleeves become tubes too, else folds that reach the other wall end up inside the arm. Section half width = distance to the outline.
        px, pad_ = 800, 8
        uv = np.c_[(x - x.min()) / H, z] * px + pad_
        im = np.zeros((int(np.ceil(uv[:, 1].max())) + pad_, int(np.ceil(uv[:, 0].max())) + pad_), np.uint8)
        part = (label[f] != 0).all(1) | (z[f] > za).any(1)
        for t in np.round(uv[f[part]]).astype(np.int32):
            cv2.fillConvexPoly(im, t, 1)
        d = cv2.distanceTransform(im, cv2.DIST_L2, 5)[tuple(np.round(uv[:, ::-1]).astype(int).T)] / px * H
        R = np.quantile(d[~body], 0.97)
        d = np.minimum(d, R)
        sv = v[~body & (d > 0.7 * R)], side[~body & (d > 0.7 * R)]
        thick = max((np.median(sv[0][sv[1] > 0.7][:, 1]) - np.median(sv[0][sv[1] < -0.7][:, 1])) / 2, 0)
        on = np.where(body, (z > za) * smooth((np.abs(x) - wt) / (0.08 * H)), 1.0)
        push += on * np.maximum(0.8 * R - thick, 0) * np.sqrt(d * (2 * R - d)) / R * side
    push = splu((diags(M) + (0.012 * H) ** 2 * L).tocsc()).solve(M * push)  # rounds the side lines
    out = v.copy()
    out[:, 1] += push
    return out, {"flat_depth_over_height": round(float(np.ptp(v[:, 1]) / H), 3), "opened_depth_over_height": round(float(np.ptp(out[:, 1]) / H), 3),
                 "torso_half_width_over_height": round(float(half.max() / H), 3), "max_move_over_height": round(float(np.abs(push).max() / H), 3)}


def reduce(v, f):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v.astype(float)), o3d.utility.Vector3iVector(f.astype(np.int32)))
    if len(f) > FACES:
        m = m.simplify_quadric_decimation(FACES)
    m.remove_degenerate_triangles(), m.remove_duplicated_triangles(), m.remove_unreferenced_vertices()
    lab, _, area = (np.asarray(x) for x in m.cluster_connected_triangles())
    m.remove_triangles_by_mask(area[lab] < 5e-4 * area.sum())
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def skin(a):
    t0 = time.time()
    z = np.load(a.raw)
    cut = f"{a.inputs}/cutouts/{a.garment}_front"
    v, f, c = z["v"].astype(float), z["f"].astype(np.int64), z["c"]
    lab = connected_components(adjacency(len(v), np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)), directed=False)[1][f[:, 0]]
    big = np.bincount(lab, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1))
    f = f[big[lab] > 0.005 * big.sum()]  # floating crumbs such as a hanger hook change the height
    used, inv = np.unique(f, return_inverse=True)
    v, c, f = v[used], c[used], inv.reshape(-1, 3)
    keep, rep = outer_skin(v, f, cut + "_inner.png", cut + "_mask.png", a.garment == "skirt")
    used, inv = np.unique(f[keep], return_inverse=True)
    sv, sf = reduce(v[used], inv.reshape(-1, 3))
    np.savez_compressed(f"{a.out}/{a.garment}_skin.npz", v=sv, f=sf, cv=v[used], c=c[used])
    rep = {"garment": a.garment, "raw_faces": len(z["f"]), "outer_faces": int(keep.sum()), "seconds_skin": round(time.time() - t0, 1)} | rep
    with open(f"{a.out}/{a.garment}_prep.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep))


def fair_cut(worn, v, f, label, za):
    """Thin-plate patch along the sleeve cut: its edge follows triangles and is ragged. Only a 1.5 % band on both sides and the strip in it move."""
    H, zr = np.ptp(v[:, 2]), (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2])
    free = np.zeros(len(v), bool)
    for k in (1, -1):
        a, b = np.flatnonzero(label == 0), np.flatnonzero(label == k)
        near = cKDTree(v[a]).query(v[b])[0] < 1e-6 * H
        cut = cKDTree(v[b[near]][:, [0, 2]])
        for q in (a, b):
            free[q] |= (cut.query(v[q][:, [0, 2]])[0] < 0.015 * H) & (zr[q] < za - 0.005) & (np.sign(v[q, 0] - np.median(v[:, 0])) == k)
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    u, count = np.unique(e, axis=0, return_counts=True)
    free[np.unique(u[count == 1])] = False
    A = adjacency(len(v), u)
    L = (diags(np.ones(len(v))) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()
    Q = (L.T @ L + 1e-7 * diags(np.ones(len(v)))).tocsr()
    i, j = np.flatnonzero(free), np.flatnonzero(~free)
    out = worn.copy()
    if len(i):
        out[i] = splu(Q[i][:, i].tocsc()).solve(1e-7 * worn[i] - Q[i][:, j] @ worn[j])
    return out, int(len(i))


def split_long(worn, others, f, limit):
    """Halves edges longer than limit (measured on worn) until none is left; neighbours share the new vertex, so nothing tears. others: arrays per vertex."""
    arrays = [worn, *others]
    for _ in range(12):
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        far = np.linalg.norm(arrays[0][u[:, 0]] - arrays[0][u[:, 1]], axis=1) > limit
        if not far.any():
            break
        new = np.full(len(u), -1)
        new[far] = len(arrays[0]) + np.arange(far.sum())
        arrays = [np.concatenate([x, ((x[u[far, 0]] + x[u[far, 1]]) / 2).astype(x.dtype)]) for x in arrays]
        cut, out = new[inv], [f[(new[inv] < 0).all(1)]]
        for k in range(3):  # rotate so that every case is written once
            a, b, c = (f[:, (k + j) % 3] for j in range(3))
            x, y, z = (cut[:, (k + j) % 3] for j in range(3))
            one, two = (x >= 0) & (y < 0) & (z < 0), (x >= 0) & (y >= 0) & (z < 0)
            out += [np.c_[a, x, c][one], np.c_[x, b, c][one], np.c_[x, b, y][two], np.c_[a, x, y][two], np.c_[a, y, c][two]]
        three = (cut >= 0).all(1)
        (a, b, c), (x, y, z) = f[three].T, cut[three].T
        out += [np.c_[a, x, z], np.c_[x, b, y], np.c_[z, y, c], np.c_[x, y, z]]
        f = np.concatenate(out)
    return (*arrays, f)


def atlas(a):
    """Input: split mesh of split_flat.py (flat, sleeves separate) and the dense colours of the skin step."""
    import xatlas
    t0 = time.time()
    k, z = np.load(a.skin), np.load(a.split)
    v, f, label = z["v"].astype(float), z["f"].astype(np.int64), z["label"]
    worn, rep = open_flat(v, f, label, float(z["za"]), a.garment == "skirt")
    # Strips between front and back are one triangle wide; opened they span 10 cm and the push-out of the engine tears them out as spikes.
    # Both sides of the sleeve cut lie on the same points; without a gap the vertex weld of the engine joins them again and slits the cloth.
    H = np.ptp(v[:, 2])
    worn[:, 0] += label * 0.012 * H * np.clip((float(z["za"]) - (v[:, 2] - v[:, 2].min()) / H) / 0.04, 0, 1)
    n = len(f)
    worn, v, lab, f = split_long(worn, [v, label.astype(float)], f, 0.015 * H)
    if (label != 0).any():
        worn, rep["cut_vertices_faired"] = fair_cut(worn, v, f, np.where(np.abs(lab) > 0.99, np.sign(lab), 0) if len(lab) else lab, float(z["za"]))
    rep["faces_added_on_long_edges"] = len(f) - n
    xa = xatlas.Atlas()
    xa.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    co, po = xatlas.ChartOptions(), xatlas.PackOptions()
    co.max_iterations, po.resolution, po.padding, po.bilinear = 1, SIZE, 3, True
    xa.generate(co, po)
    vm, fa, uv = xa[0]
    fa = fa.astype(np.int64)
    va = v[vm]
    face, bary = raster(uv, fa)
    have = face >= 0
    p = (va[fa[face[have]]] * bary[have][..., None]).sum(1)
    d, i = cKDTree(k["cv"]).query(p, k=4, workers=8)
    w = 1 / np.maximum(d, 1e-6)
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[have] = (k["c"][i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    img = pad(img, have)
    np.savez_compressed(f"{a.out}/{a.garment}_atlas.npz", v=va, f=fa, uv=uv, img=(img * 255 + 0.5).astype(np.uint8), worn=worn[vm])
    save_glb(f"{a.out}/{a.garment}_mode1.glb", worn[vm], fa, uv, img)
    path = f"{a.out}/{a.garment}_prep.json"
    old = json.load(open(path)) if os.path.isfile(path) else {"garment": a.garment}
    rep = old | {"atlas_faces": len(fa), "charts": int(xa.chart_count), "texel_coverage": round(float(have.mean()), 3)} | rep | {"seconds_atlas": round(time.time() - t0, 1)}
    with open(path, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep))


def to_lab(rgb):
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def to_rgb(lab):
    return cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3).clip(0, 1)


def back(a):
    t0 = time.time()
    z = np.load(a.atlas)
    with open(a.axes) as fh:
        R = np.array(json.load(fh)["axes"]["rotation"], float)
    v, f, uv, img = z["v"] @ R.T, z["f"], z["uv"], z["img"].astype(np.float32) / 255  # front view = from -Y, +X = image right
    rgba = cv2.imread(f"{a.inputs}/cutouts/{a.garment}_back_delit_rgba.png", cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(f"{a.inputs}/cutouts/{a.garment}_back_mask.png", cv2.IMREAD_GRAYSCALE) > 127
    rgb = rgba[..., 2::-1].astype(np.float32) / 255
    # 4 px inside the outline, then colours grow outwards: no floor or hanger pixel can reach the cloth.
    core = cv2.erode((mask & (rgba[..., 3] > 250)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    rgb = pad(rgb, core)
    ys, _ = np.where(mask)
    r0, r1 = ys.min(), ys.max()
    rows = np.arange(r0, r1 + 1)
    pl = np.array([np.flatnonzero(mask[r])[0] if mask[r].any() else np.nan for r in rows], float)
    pr = np.array([np.flatnonzero(mask[r])[-1] if mask[r].any() else np.nan for r in rows], float)

    # Outline of the mesh at the same relative heights. Width is matched row by row: the photo outline lands on the mesh outline.
    fv = v[f].reshape(-1, 3)
    zlo, zhi = v[:, 2].min(), v[:, 2].max()
    nb = 200
    b = np.clip(((zhi - fv[:, 2]) / (zhi - zlo) * nb).astype(int), 0, nb - 1)
    ml, mr = np.full(nb, np.inf), np.full(nb, -np.inf)
    np.minimum.at(ml, b, fv[:, 0]), np.maximum.at(mr, b, fv[:, 0])
    g = (np.arange(nb) + 0.5) / nb
    t = (rows - r0) / (r1 - r0)
    fix = lambda x, k: gaussian_filter1d(np.interp(np.arange(len(x)), np.flatnonzero(np.isfinite(x)), x[np.isfinite(x)]), k, mode="nearest")
    ml, mr, pl, pr = fix(ml, 2), fix(mr, 2), fix(pl, 6), fix(pr, 6)

    face, bary = raster(uv, f)
    have = face >= 0
    fa, ba = face[have], bary[have][..., None]
    p = (v[f[fa]] * ba).sum(1)
    # Smooth normals on welded positions (the atlas splits vertices at its seams).
    _, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    inv = inv.ravel()
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nw = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(nw, inv[f[:, k]], fn)
    nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
    n = (nw[inv][f[fa]] * ba).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    s = np.clip((zhi - p[:, 2]) / (zhi - zlo), 0, 1)
    x01 = (p[:, 0] - np.interp(s, g, ml)) / np.maximum(np.interp(s, g, mr) - np.interp(s, g, ml), 1e-6)
    row = r0 + s * (r1 - r0)
    left, right = np.interp(s, t, pl), np.interp(s, t, pr)
    # The side wall of the flat mesh has depth but no width: unrolled inwards, else the outline pixel is drawn out into streaks.
    wide = np.maximum(np.interp(s, g, mr) - np.interp(s, g, ml), 1e-6)
    edge = np.minimum(x01, 1 - x01) * wide
    reach = 0.12 * (zhi - zlo)
    front_y = np.quantile(v[:, 1], 0.05)
    mid_y = (front_y + np.quantile(v[:, 1], 0.95)) / 2
    x01 = np.clip(x01 + np.where(x01 < 0.5, 1, -1) * np.clip(p[:, 1] - mid_y, 0, 0.06 * (zhi - zlo)) * np.clip(1 - edge / reach, 0, 1) / wide, 0, 1)
    col = right - x01 * (right - left)  # seen from behind, +X is on the left
    grid = lambda x: np.resize(x.astype(np.float32), (len(x) // 4096 + 1, 4096))  # remap refuses more than 32767 rows
    photo = cv2.remap(rgb, grid(col), grid(row), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:len(col)]

    # Visible from behind: nothing between the texel and +Y.
    scene = raycaster(v, f)
    eps = 2e-3 * (zhi - zlo)
    o = p + n * eps + [0, eps, 0]
    seen = ~np.isfinite(rays(scene, o, np.array([0, 1.0, 0])))
    ny = n[:, 1]
    # Blend by the direction of the opened cloth, not of the flat one: there the side wall is so steep that the change would be a hard line.
    wv = (z["worn"] @ R.T)
    wn = np.cross(wv[f[:, 1]] - wv[f[:, 0]], wv[f[:, 2]] - wv[f[:, 0]])
    acc = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, inv[f[:, k]], wn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    wp = np.zeros((inv.max() + 1, 3))
    wp[inv] = wv
    L, M = cotan(wp, inv[f])
    ws = splu((diags(M) + (0.03 * (zhi - zlo)) ** 2 * L).tocsc()).solve(M[:, None] * acc)
    ws /= np.maximum(np.linalg.norm(ws, axis=1, keepdims=True), 1e-9)
    turn = (ws[inv][f[fa]] * ba).sum(1)[:, 1]
    w = smooth(turn / 0.5) * seen
    # Tone at the side line follows the model's own colour and fades to the true photo colour towards the middle of the back.
    model = img[have]
    side = seen & (np.abs(turn) < 0.35)
    dl = np.median(to_lab(model[side]), 0) - np.median(to_lab(photo[side]), 0) if side.sum() > 500 else np.zeros(3)
    fade = 1 - smooth(turn / 0.98)
    photo = to_rgb(to_lab(photo) + fade[:, None] * dl)
    out = img.copy()
    out[have] = model * (1 - w[:, None]) + photo * w[:, None]
    out = pad(out, have)
    save_glb(f"{a.out}/{a.garment}_mode2.glb", z["worn"], f, uv, out)
    rep = {"garment": a.garment, "geometry_changed": False, "texels_from_back_photo": round(float((w > 0.5).mean()), 4),
           "back_facing_texels_hidden": round(float((~seen & (ny > 0.2)).mean()), 4), "side_line_lab_offset": [round(float(x), 2) for x in dl],
           "outline_match": "row-wise photo width -> mesh width, 200 rows", "delta_time_sec": round(time.time() - t0, 2), "delta_vram_gb": 0.0,
           "device": "cpu"}
    with open(f"{a.out}/{a.garment}_mode2_bake.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["skin", "atlas", "back"])
    ap.add_argument("--garment", required=True)
    ap.add_argument("--raw"), ap.add_argument("--skin"), ap.add_argument("--split"), ap.add_argument("--atlas"), ap.add_argument("--axes"), ap.add_argument("--inputs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"skin": skin, "atlas": atlas, "back": back}[args.step](args)
