#!/usr/bin/env python3
"""Stage 2b: project the selfie to the GNM skin UV, exclude hair, remove lighting, complete unseen skin.

CPU only, .venv-ai. Writes textures/_work.npz (inputs of author_skin_layers.py) and delight_report.json.
Work happens in log-linear RGB: photo = log albedo + log shading.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from common import (RES, blur, gnm_topology, interp, lin_to_lab, masked_blur, noise3, pad, raster, smooth_normals,
                    smoothstep, srgb_to_lin)

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
KEEP_SYMMETRIC_L = 0.30   # share of left/right-symmetric low-frequency lightness kept (the rest is shading)
KEEP_SYMMETRIC_C = 0.70   # share of symmetric low-frequency chroma kept (blood flow, warm zones)
# Mean face skin albedo: hue of the photo; chroma ~20 % above it because ACES 2.0 and surface gloss desaturate the render.
TARGET_LAB = (67.5, 16.5, 27.0)


def sh_basis(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], -1)


def hidden_vertices(v, tris, among):
    """1 for vertices in `among` that no camera in front of the face can see (nostril interior)."""
    seen = np.zeros(len(v), bool)
    c = v[among].mean(0)
    keep = (np.linalg.norm(v[tris].mean(1) - c, axis=1) < 0.06)
    for yaw, pitch in ((0, 0), (50, 0), (-50, 0), (0, 25), (0, -20), (30, -20), (-30, -20)):
        y, p = np.radians([yaw, pitch])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        q = (v - c) @ (rx @ ry).T
        xy, depth = q[:, :2] * 5000 + 350, 1 - q[:, 2]   # 0.2 mm pixels
        _, _, zb = raster(xy[tris[keep]], 700, 700, depth[tris[keep]])
        i = np.clip(xy.astype(int), 0, 699)
        seen |= depth <= zb[i[:, 1], i[:, 0]] + 0.0012
    return (among & ~seen).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--dir", required=True, help="outputs/gate1")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.1f}s] {s}", flush=True)
    out = os.path.join(a.dir, "textures")
    os.makedirs(out, exist_ok=True)
    fit, seg = np.load(f"{a.dir}/gnm_head_params.npz"), np.load(f"{a.dir}/photo_masks.npz")
    photo = srgb_to_lin(np.asarray(Image.open(a.image).convert("RGB")).astype(np.float32) / 255)
    H, W = photo.shape[:2]
    quads, quad_uv, G, mirror = gnm_topology()

    # --- UV raster of the skin component -------------------------------------------------
    skin_q = (G["skin"][quads] > 0.5).all(1)
    split = np.array([[0, 1, 2], [0, 2, 3]])
    st = quads[skin_q][:, split].reshape(-1, 3)
    suv = quad_uv[skin_q][:, split].reshape(-1, 3, 2)
    px = np.stack([suv[..., 0] * RES, (1 - suv[..., 1]) * RES], -1)
    idx, bary, _ = raster(px, RES, RES)
    cov = idx >= 0
    posed, rest = fit["posed_verts"], fit["unposed_expression_verts"]
    P = interp(posed, st, idx, bary)
    N = interp(smooth_normals(posed, quads), st, idx, bary)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    R = interp(rest, st, idx, bary) * 1000  # mm, canonical head
    # Local texel size (mm per texel) from the UV Jacobian.
    e1, e2 = rest[st[:, 1]] - rest[st[:, 0]], rest[st[:, 2]] - rest[st[:, 0]]
    d1, d2 = px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)[:, None]
    mu = np.linalg.norm((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, axis=1) * 1000
    mv = np.linalg.norm((e2 * d1[:, :1] - e1 * d2[:, :1]) / det, axis=1) * 1000
    mm = np.zeros((RES, RES, 2), np.float32)
    mm[cov] = np.stack([mu, mv], -1)[idx[cov]]
    mm = np.clip(masked_blur(mm, cov.astype(np.float32), 12)[0], 0.02, 0.6)
    ppm = 1 / float(np.median(mm[cov & (G["hockey_mask"][st[idx]] > 0.5).all(-1)]))
    say(f"UV raster: coverage {cov.mean():.3f}, face {ppm:.1f} texel/mm, "
        f"mirror check {np.abs(R[:, ::-1][cov & cov[:, ::-1]][:, 0] + R[cov & cov[:, ::-1]][:, 0]).mean():.2f} mm")

    # --- projection and visibility --------------------------------------------------------
    K, E = fit["K"], fit["world_to_camera"]
    cam = lambda p: p @ E[:3, :3].T + E[:3, 3]
    vc = cam(posed)
    vp = np.stack([K[0, 0] * vc[:, 0] / vc[:, 2] + K[0, 2], K[1, 1] * vc[:, 1] / vc[:, 2] + K[1, 2]], -1)
    all_t = quads[:, split].reshape(-1, 3)
    iidx, _, zb = raster(vp[all_t], W, H, vc[all_t][..., 2])
    eye_v = G["eyes"] > 0.5
    eye_img = ((iidx >= 0) & eye_v[all_t[iidx]].all(-1)).astype(np.uint8)
    Pc = cam(P)
    z = np.maximum(Pc[..., 2], 1e-6)
    ix = (K[0, 0] * Pc[..., 0] / z + K[0, 2]).astype(np.float32)
    iy = (K[1, 1] * Pc[..., 1] / z + K[1, 2]).astype(np.float32)
    ix[~cov], iy[~cov] = -10, -10
    samp = lambda im, m=cv2.INTER_LINEAR, b=0: cv2.remap(im, ix - 0.5, iy - 0.5, m, borderMode=cv2.BORDER_CONSTANT,
                                                         borderValue=b)
    zf = np.where(np.isfinite(zb), zb, 1e3).astype(np.float32)
    visible = cov & (z <= samp(zf, cv2.INTER_NEAREST, 1e3) + 0.0025)
    centre = -E[:3, :3].T @ E[:3, 3]
    view = centre - P
    view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-6)
    cos = np.clip((view * N).sum(-1), 0, 1)

    # --- photo-space exclusion masks -------------------------------------------------------
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    lum = photo @ LUM
    hair = (seg["hair"] > 0).astype(np.uint8)
    near_hair = cv2.dilate(hair, ell(75)) > 0
    # Loose strands: thin structures darker than their surroundings, close to hair or outside the face mask.
    closed = cv2.morphologyEx(np.log(lum + 0.01), cv2.MORPH_CLOSE, ell(9))
    strand = ((closed - np.log(lum + 0.01)) > 0.10) & near_hair & (seg["eyebrow"] == 0)
    hair = cv2.dilate(hair, ell(16)) | cv2.dilate(strand.astype(np.uint8), ell(4))
    hair[cv2.dilate(seg["eyebrow"], ell(10)) > 0] = 0
    bad = hair | cv2.dilate((seg["clothing"] > 0).astype(np.uint8), ell(10)) | (seg["person"] == 0).astype(np.uint8)
    eye_bad = cv2.dilate(eye_img, ell(4))

    raw = np.log(np.maximum(cv2.remap(photo, ix - 0.5, iy - 0.5, cv2.INTER_CUBIC), 0.004))
    bad_uv = (samp(bad.astype(np.float32)) > 0.02) | ~visible
    # Photo masks also hit the back of the head along the same ray: keep them on the surface nearest the camera.
    first = cov & (z <= samp(zf, cv2.INTER_NEAREST, 1e3) + 0.03)
    eye_uv = (samp(eye_bad.astype(np.float32)) > 0.3) & first
    brow = blur(((samp((seg["eyebrow"] > 0).astype(np.float32)) > 0.5) & first).astype(np.float32), 0.4 * ppm)
    below_jaw = 1 - smoothstep(R[..., 1] + 0.55 * np.clip(R[..., 2] - 60, -60, 20),
                               float(rest[G["chin_region"] > 0.5, 1].min() * 1000) - 12,
                               float(rest[G["chin_region"] > 0.5, 1].min() * 1000) + 2)
    front = smoothstep(cos, 0.30, 0.62) * (1 - below_jaw)
    hard = bad_uv | (cos < 0.25) | ~cov
    dist = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 5) / ppm
    # Long feather toward hair and silhouette, short one around nose, mouth and eyes.
    centre_face = smoothstep(-np.abs(R[..., 0]), -44, -30) * (R[..., 1] < float(rest[G["right_brow_region"] > .5, 1].max() * 1000))
    w_photo = front * smoothstep(dist, 0.2, 8.0 - 6.5 * centre_face) * (~eye_uv)
    w_detail = front * smoothstep(dist, 0.3, 3.0) * smoothstep(
        cv2.distanceTransform((~eye_uv).astype(np.uint8), cv2.DIST_L2, 5) / ppm, 0.0, 0.5)
    valid = (~hard) & (~eye_uv) & (below_jaw < 0.9)
    say(f"projected: photo weight covers {(w_photo > 0.5).sum() / cov.sum():.2f} of the skin UV")

    # --- identity features that must not be treated as lighting -----------------------------
    zone = lambda g: interp(np.clip(G[g], 0, 1), st, idx, bary)
    lips = np.maximum(zone("upper_lip"), zone("lower_lip"))
    grey = raw @ LUM
    dog = blur(grey, 0.5 * ppm) - masked_blur(grey, valid.astype(np.float32), 5 * ppm)[0]
    right_cheek = valid & (R[..., 0] < -25) & (np.abs(R[..., 1] - float(rest[G["right_eye"] > .5, 1].mean() * 1000) + 30) < 20)
    lab_i, n = ndi.label((dog < -0.35) & right_cheek & (brow < 0.05))
    if not n:
        raise SystemExit("right cheek mole not found")
    area = ndi.sum_labels(np.ones_like(lab_i), lab_i, range(1, n + 1))
    core = lab_i == 1 + int(np.argmax(area))
    cy, cx = [float(c.mean()) for c in np.where(core)]
    mole_diam = 2 * float(np.sqrt((core * mm[..., 0] * mm[..., 1]).sum() / np.pi))
    mole = blur((cv2.dilate(core.astype(np.uint8), ell(int(0.7 * ppm))) > 0).astype(np.float32), 0.3 * ppm)
    mole_xyz = R[int(cy), int(cx)]
    photo_xy = [float(ix[int(cy), int(cx)]), float(iy[int(cy), int(cx)])]
    say(f"mole: diameter {mole_diam:.1f} mm at canonical {mole_xyz.round(1)} mm, photo px {np.round(photo_xy)}")

    lid = smoothstep(-cv2.distanceTransform((~eye_uv).astype(np.uint8), cv2.DIST_L2, 5) / ppm, -4.5, -2.5)
    nostril = (dog < -0.5) & (np.abs(R[..., 0]) < 24) & (zone("nose_region") > 0.05)
    nostril = blur(cv2.dilate(nostril.astype(np.uint8), ell(int(0.6 * ppm))).astype(np.float32), 0.4 * ppm)
    lip_soft = blur((lips > 0.3).astype(np.float32), 0.8 * ppm)
    # Small dark spots stay on their own side when texture is mirrored.
    spot = blur(grey, 0.15 * ppm) - blur(grey, 1.0 * ppm)
    creases = cv2.dilate((np.max([nostril, lip_soft, lid, brow], 0) > 0.1).astype(np.uint8), ell(int(4 * ppm))) > 0
    n_s, lab_s, st_s, ctr_s = cv2.connectedComponentsWithStats(((spot < -0.07) & valid & ~creases).astype(np.uint8))
    bw, bh, ar = st_s[:, 2] / ppm, st_s[:, 3] / ppm, st_s[:, 4]
    ok = (np.maximum(bw, bh) < 2.2) & (np.maximum(bw, bh) > 0.4) & (ar > 0.5 * st_s[:, 2] * st_s[:, 3])
    ok[0] = False
    # Real moles are isolated; dense groups are pores or stubble-like texture.
    crowd = np.array([(np.hypot(*(ctr_s[ok] - q).T) < 5 * ppm).sum() for q in ctr_s]) - 1
    ok &= crowd <= 1
    spots = blur(cv2.dilate(ok[lab_s].astype(np.uint8), ell(int(0.5 * ppm))).astype(np.float32), 0.3 * ppm)
    feature = np.clip(np.max([brow * 1.6, lip_soft * 1.6, lid, mole * 2, nostril * 1.6], axis=0), 0, 1)

    # --- lighting removal --------------------------------------------------------------------
    grown = cv2.dilate((np.maximum(nostril, lip_soft) > 0.1).astype(np.uint8), ell(int(2.0 * ppm))) > 0
    clean = valid & (feature < 0.1) & (cos > 0.4) & ~grown
    sel = np.random.default_rng(0).choice(np.flatnonzero(clean), 120000, replace=False)
    B = sh_basis(N.reshape(-1, 3)[sel])
    coef = np.zeros((9, 3))
    y = raw.reshape(-1, 3)[sel]
    wt = np.ones(len(sel))
    for _ in range(25):  # robust: highlights and creases are outliers, highlights more so
        reg = 1e-3 * len(sel) * np.diag([0] + [1] * 8)
        coef = np.linalg.solve((B * wt[:, None]).T @ B + reg, (B * wt[:, None]).T @ y)
        r = (y - B @ coef) @ LUM
        wt = 1 / (1 + (r / np.where(r > 0, 0.06, 0.12)) ** 2)
    shade = (sh_basis(N) @ coef).astype(np.float32)
    flat = raw - shade + shade[clean].mean(0)
    low, _ = masked_blur(flat, (clean * (0.05 + w_photo)).astype(np.float32), 6 * ppm)
    high = flat - low
    mean = low[clean].mean(0)
    flip = lambda x: x[:, ::-1]
    wl = np.minimum(w_photo + 1e-3, 1)
    sym = (low * wl[..., None] + flip(low * wl[..., None])) / (wl + flip(wl))[..., None]
    asym_l = (low - sym) @ LUM
    dl = (sym - mean) @ LUM
    dc = (sym - mean) - dl[..., None]
    low_out = np.clip(KEEP_SYMMETRIC_L * dl, -0.12, 0.08)[..., None] + 0.04 * np.tanh(KEEP_SYMMETRIC_C * dc / 0.04)

    # Glossy skin: bright, desaturated, sparkling texture. Use the matte mirrored texture there.
    gloss = smoothstep(blur(np.maximum(asym_l, 0) + np.maximum(blur(high @ LUM, 0.8 * ppm), 0), 1.5 * ppm), 0.05, 0.16)
    usable = flip((1 - gloss) * w_detail * (1 - feature) * (1 - np.minimum(spots, 1))) * (1 - feature)
    g = blur(gloss * usable, 1.0 * ppm)[..., None]
    high = high * (1 - g) + flip(high) * g
    # Glossy skin without a matte counterpart: sub-surface colour stays, glints are damped.
    unmatched = gloss * (1 - g[..., 0]) * (1 - feature)
    high *= (1 - 0.9 * unmatched)[..., None]
    w_detail = w_detail * (1 - 0.7 * unmatched)   # synthetic matte skin fills in
    hl = high @ LUM
    hc = high - hl[..., None]
    # The photo is 8-bit: pixel-scale chroma is quantisation noise once the lighting is divided out.
    hc = blur(hc, 0.45 * ppm)
    lim = 0.05
    pos = np.where(hl > 0, lim * np.tanh(hl / lim), hl)
    hc *= (1 - 0.8 * smoothstep(hl, 0.03, 0.15))[..., None]   # highlight tint is light, not pigment
    keep = np.clip(brow * 1.6 + mole * 2 + lid + lip_soft + spots, 0, 1)
    # Medium-scale chroma outside features is bounce light; in near-black creases it is only noise.
    hc -= 0.95 * masked_blur(hc, np.maximum(1 - keep, 0.02), 1.5 * ppm)[0] * (1 - keep)[..., None]
    crease = np.clip(blur(grown.astype(np.float32), 0.8 * ppm) * (1 - lip_soft) * (1 - mole), 0, 1)
    hc *= (1 - crease)[..., None]
    neg = np.maximum(pos, -0.11 - 2.5 * keep)                 # creases: leave the shape to geometry
    # Medium-scale residual shading (1.5-6 mm) is mostly form, not pigment.
    med = masked_blur(neg, np.maximum(1 - keep, 0.02), 1.5 * ppm)[0]
    neg = neg - 0.95 * med * (1 - keep)
    lw = (lips > 0.4).astype(np.float32)
    neg -= 0.9 * masked_blur(neg, lw + 1e-4, 1.0 * ppm)[0] * lip_soft   # wet-lip glare and lip form shading
    neg *= 1 - 0.55 * lid * (1 - np.clip(brow * 1.6, 0, 1))   # eyelid crease: half of its darkness is occlusion
    neg *= 1 - 0.4 * lip_soft
    high = neg[..., None] + hc
    say(f"lighting removed: gloss area {(gloss[clean] > 0.5).mean():.2f} of clean skin")

    # --- synthetic skin for everything the photo does not show ---------------------------------
    # Brow and lash hair: dark brown (part of the skin hue) instead of the neutral grey of the photo.
    hair_px = np.clip(brow * 1.6 + 0.3 * lid, 0, 1) * smoothstep(-neg, 0.15, 0.8) * (~eye_uv)
    pts = R[cov]
    stat = clean & (w_detail > 0.9) & (gloss < 0.2)
    bands, prev = [], high @ LUM
    for s in (0.18, 0.4, 0.9, 2.0):
        cur = blur(prev, s * ppm)
        bands.append(float((prev - cur)[stat].std()))
        prev = cur
    syn = np.zeros((RES, RES, 3), np.float32)
    v = sum(k * b * noise3(pts, s, 11 + i)
            for i, (k, b, s) in enumerate(zip((1, 0.9, 0.6, 0.35), bands, (0.25, 0.55, 1.2, 2.6))))
    v += 0.006 * noise3(pts, 11, 21) + 0.008 * noise3(pts, 30, 22)
    red = 0.004 * noise3(pts, 6, 23) + 0.007 * noise3(pts, 18, 24)
    syn[cov] = v[:, None] + red[:, None] * np.array([0.6, -0.6, -0.5], np.float32)
    ears = blur(zone("ears"), 2 * ppm)
    top = smoothstep(R[..., 1], float(rest[:, 1].max() * 1000) - 60, float(rest[:, 1].max() * 1000) - 15)
    tint = ears[..., None] * np.array([0.03, -0.07, -0.06]) + top[..., None] * np.array([0.02, 0.025, 0.02])
    syn += tint.astype(np.float32)

    wb = np.clip(blur(w_photo, 3 * ppm), 0, 1) * smoothstep(w_photo, 0, 0.15)
    logalb = low_out * wb[..., None] + high * w_detail[..., None] + syn * (1 - w_detail)[..., None]
    logalb += mean

    # Eyelid margin: replace eyeball pixels by wet, darker lid skin; keep the photographed lash line.
    hidden = eye_uv | ((zone("eye_sockets") > 0.5) & ~visible)
    hidden = cv2.morphologyEx(hidden.astype(np.uint8), cv2.MORPH_CLOSE, ell(int(3 * ppm))) & cov
    lidm = blur(hidden.astype(np.float32), 0.25 * ppm)[..., None]
    # The fitted eye opening is ~1 mm smaller than the photographed one, so the first millimetres of lid skin
    # received sclera, glints and canthus shadow. Refill them from the lid skin further out.
    to_eye = cv2.distanceTransform((hidden == 0).astype(np.uint8), cv2.DIST_L2, 5) / ppm
    ey = [rest[G[g] > .5].mean(0) * 1000 for g in ("right_eye", "left_eye")]
    e_c = np.where(R[..., :1] < 0, ey[0], ey[1])
    upper = smoothstep(R[..., 1] - e_c[..., 1], -1.0, 2.0)
    nasal = smoothstep((e_c[..., 0] - R[..., 0]) * np.sign(e_c[..., 0]), 9.0, 13.0)
    temporal = smoothstep((R[..., 0] - e_c[..., 0]) * np.sign(e_c[..., 0]), 10.0, 14.0)
    near = to_eye < 14
    reach = 0.9 + 0.9 * (1 - upper) + 3.0 * nasal + 3.2 * temporal
    ring = 1 - smoothstep(to_eye, 0.6 * reach, 1.4 * reach)
    src = near * (to_eye > 1.4 * reach) * (w_detail > 0.3) * smoothstep(logalb @ LUM - mean @ LUM, -0.45, -0.2)
    fill = masked_blur(logalb, src.astype(np.float32) + 1e-4 * near, 2.2 * ppm)[0]
    # Photographed lower lashes flatten into a grey band without lash geometry: mostly blend them out too.
    ring = np.maximum(ring, 0.8 * (1 - upper) * (1 - smoothstep(to_eye, 4.0, 7.0)))
    ring = (ring * near)[..., None]
    skin_hue = mean - mean @ LUM
    fill = (fill @ LUM)[..., None] + 0.3 * (fill - (fill @ LUM)[..., None]) + 0.7 * skin_hue
    hair_px = hair_px * (1 - ring[..., 0])
    logalb = logalb * (1 - ring) + (fill + 0.6 * syn) * ring
    # Lash roots (no eyelash geometry): a thin dark line on the upper margin, faint on the lower one.
    root = np.exp(-(to_eye / (0.30 + 0.35 * upper)) ** 2) * near * (1 - nasal) * (0.30 + 0.95 * upper)
    logalb -= (root[..., None] * np.array([1.0, 1.05, 1.05], np.float32)).astype(np.float32)
    logalb = logalb * (1 - lidm) + (mean + np.array([-0.45, -0.95, -0.95], np.float32)
                                      - 0.9 * upper[..., None]) * lidm
    # Lip area the photo cannot show (between the closed lips): median photographed lip colour.
    seen = (lips > 0.5) & (w_detail > 0.5)
    lip_col = np.median(logalb[seen], 0)
    full = cv2.morphologyEx((lips > 0.3).astype(np.uint8), cv2.MORPH_CLOSE, ell(int(9 * ppm)))
    lipf = blur(full.astype(np.float32), 0.5 * ppm) * (1 - blur(((w_detail > 0.5) & cov).astype(np.float32), 0.5 * ppm))
    lipf = np.clip(lipf * 1.3, 0, 1)[..., None]
    logalb = logalb * (1 - lipf) + (lip_col + syn) * lipf
    # Upper lip was in shade, lower lip in light: pull both toward the common lip colour.
    lip_low = masked_blur(logalb, (lips > 0.4).astype(np.float32), 2.5 * ppm)[0]
    logalb += 0.9 * lip_soft[..., None] * (lip_col - np.array([0.40, 0.44, 0.36], np.float32) - lip_low)
    # Nostril openings and their interior: dark, or subsurface light makes them glow.
    # Defined by geometry (nose surface seen from no outside direction), because alar creases are dark in photos too.
    inner = interp(hidden_vertices(rest, all_t, G["nose_region"] > 0.05), st, idx, bary) * smoothstep(-R[..., 1], -float(R[int(cy), int(cx), 1]) - 6, -float(R[int(cy), int(cx), 1]) + 0)
    logalb -= 1.6 * smoothstep(blur(inner, 0.4 * ppm), 0.35, 0.9)[..., None]
    # Inside of mouth.
    sock = zone("mouth_sock")[..., None]
    logalb = logalb * (1 - sock) + np.log(np.array([0.30, 0.08, 0.07], np.float32)) * sock

    # Overall skin colour: match the mean face albedo to a physically plausible value.
    ltone = (logalb @ LUM)[..., None]
    skin_c = mean - mean @ LUM
    logalb += 0.85 * hair_px[..., None] * (ltone - 0.30 + 0.7 * skin_c - logalb)
    alb = np.exp(logalb)
    ref = clean & (w_photo > 0.8)
    lin_target = cv2.cvtColor(np.array([[TARGET_LAB]], np.float32), cv2.COLOR_Lab2LRGB)[0, 0]
    gain = lin_target / alb[ref].mean(0)
    alb = np.clip(alb * gain, 0.004, 0.95).astype(np.float32)

    # --- report -----------------------------------------------------------------------------
    c = np.abs(np.abs(R[..., 0]) - 38) < 14
    yc = float(rest[G["right_eye"] > .5, 1].mean() * 1000)
    cheek = c & (R[..., 1] < yc - 18) & (R[..., 1] > yc - 52) & (mole < 0.01) & cov & (w_photo > 0.5)
    Lp, La = lin_to_lab(np.exp(raw)), lin_to_lab(alb)
    vl, vr = cheek & (R[..., 0] < 0), cheek & (R[..., 0] > 0)
    rep = {
        "photo_cheek_L_viewer_left": float(Lp[vl][:, 0].mean()), "photo_cheek_L_viewer_right": float(Lp[vr][:, 0].mean()),
        "albedo_cheek_L_viewer_left": float(La[vl][:, 0].mean()), "albedo_cheek_L_viewer_right": float(La[vr][:, 0].mean()),
        "albedo_face_mean_lab": [float(x) for x in La[ref].mean(0)], "photo_face_mean_lab": [float(x) for x in Lp[ref].mean(0)],
        "mole_diameter_mm": mole_diam, "mole_canonical_mm": [float(x) for x in mole_xyz], "mole_photo_px": photo_xy,
        "mole_uv_px": [cx, cy], "texels_per_mm_face": ppm, "detail_band_std": bands, "runtime_sec": time.time() - t0}
    rep["photo_cheek_delta_L"] = abs(rep["photo_cheek_L_viewer_left"] - rep["photo_cheek_L_viewer_right"])
    rep["albedo_cheek_delta_L"] = abs(rep["albedo_cheek_L_viewer_left"] - rep["albedo_cheek_L_viewer_right"])
    rep = json.loads(json.dumps(rep), parse_float=lambda x: round(float(x), 4))
    with open(f"{a.dir}/delight_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    np.savez(f"{a.dir}/_work.npz", alb=alb.astype(np.float16), cov=cov, R=R.astype(np.float32), mm=mm.astype(np.float16),
             ppm=ppm, mole=mole.astype(np.float16), core=core, brow=brow.astype(np.float16), lips=lips.astype(np.float16),
             lid=lid.astype(np.float16), feature=feature.astype(np.float16), nostril=nostril.astype(np.float16),
             w_photo=w_photo.astype(np.float16), w_detail=w_detail.astype(np.float16), ears=ears.astype(np.float16),
             spots=spots.astype(np.float16), eye_uv=eye_uv, sock=sock[..., 0].astype(np.float16), gloss=gloss.astype(np.float16))
    say(json.dumps({k: rep[k] for k in ("photo_cheek_delta_L", "albedo_cheek_delta_L", "albedo_face_mean_lab")}))


if __name__ == "__main__":
    main()
