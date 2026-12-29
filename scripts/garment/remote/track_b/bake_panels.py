#!/usr/bin/env python3
"""Photo -> texture of the sewing-pattern panels. CPU, render-python (numpy, scipy, cv2 only).

  bake_panels.py --stem DIR/name --garment blazer|skirt|shirt --mode front_only|front_back --out DIR [--size 4096]

--stem: <stem>_gim.npz and <stem>_flat.npz of infer_swifttailor.py. Writes base_color.png, normal.png and bake_report.json for
fit_garment.py --textures-dir. Every texel knows its panel, so front cloth never reaches the back:
  part (torso, sleeve, skirt, waistband, collar), side (front/back), a = 0..1 along the part, b = -1..1 between its two side seams.
(a, b) is looked up in the photo region of the same part. front_only: back panels get cloth synthesised from clean front patches.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, label as cc
from scipy.spatial import cKDTree

GB = "/home/higgs/garment-bench"
SHARED = f"{GB}/shared_inputs/gate1_garment"
NAMES = [x.strip() for x in open(f"{GB}/worktrees/garment-track-b/vendor/garment-gen/configs/panel_names.txt")]
GRID = 512
FABRIC = {"blazer": "wool", "skirt": "tweed", "shirt": "cotton"}
# relief: height of photo detail (mm per unit of log luminance); yarn: weave pitch in mm that the texture can still resolve.
RELIEF = {"blazer": 0.9, "skirt": 0.5, "shirt": 1.1}


# --- photo ------------------------------------------------------------------------------------------------------------
def fill_out(rgb, ok, blur=0):
    """Pixels outside ok take the nearest inside colour."""
    i = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return rgb[i[0], i[1]]


class Photo:
    """De-lit cutout of one view with the regions of torso and sleeves."""

    def __init__(self, garment, view, meta):
        k = f"{SHARED}/cutouts/{garment}_{view}"
        im = cv2.imread(k + "_delit_rgba.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        self.m = m = meta["garments"][garment]["views"][view]
        self.view, self.garment = view, garment
        mask = im[..., 3] > 0.5
        lab, n = cc(mask)
        mask = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
        self.mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0  # hanger bar, zip slot
        inner = cv2.imread(k + "_inner.png", cv2.IMREAD_GRAYSCALE)
        self.inner = inner > 127 if inner is not None else np.zeros_like(mask)
        x0, y0, x1, y1 = m["mask_bbox_px"]
        self.y0, self.y1, self.H, self.axis = y0, y1, y1 - y0, m["axis_x_px"]
        core = cv2.erode((mask & ~self.inner).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        self.rgb = fill_out(im[..., :3], core)
        self.core = core
        self.sleeved = "cuff_centres_px" in m
        ys = np.arange(mask.shape[0])
        self.lim = np.full((len(ys), 2), np.nan)  # torso limits left, right of the axis (px, positive)
        for y in range(int(y0), int(y1)):
            r = np.flatnonzero(self.mask[y])
            if len(r):
                self.lim[y] = self.axis - r[0], r[-1] - self.axis
        if self.sleeved:
            ty = np.mean([p[1] for p in m["shoulder_tips_px"]])
            tip = [self.axis - m["shoulder_tips_px"][0][0], m["shoulder_tips_px"][1][0] - self.axis]
            gy = y0 + m["armpit_gap_start"] * self.H
            pit = min(gy, ty + 0.30 * self.H if garment == "blazer" else gy)
            for j in (0, 1):
                half = np.full(len(ys), np.nan)
                for y in range(int(gy) + 8, int(y1)):  # run of the mask that contains the axis
                    row = self.mask[y]
                    x = int(self.axis)
                    if not row[x]:
                        near = np.flatnonzero(row[x - 150:x + 150])
                        if not len(near):
                            continue
                        x = x - 150 + near[np.argmin(np.abs(near - 150))]
                    step = -1 if j == 0 else 1
                    e = x
                    while 0 < e < len(row) - 1 and row[e]:
                        e += step
                    half[y] = abs(e - self.axis)
                ok = np.flatnonzero(~np.isnan(half))
                below = float(np.median(half[ok[:25]]))
                w = np.interp(ys, [ty, (ty + pit) / 2, pit, gy + 8], [tip[j], 0.93 * tip[j] + 0.0 * below, below, below])
                w[ok] = half[ok]
                top = ys < ty
                w[top] = np.where(np.isnan(self.lim[top, j]), 0, self.lim[top, j])
                hold = int(y1 - (0.16 if garment == "blazer" else 0.13) * self.H)  # rounded hem corners are handled by the hem curve
                w[hold:] = w[hold]
                if m["armpit_gap_start"] > 0.8:  # hanging sleeves cover the side seams: the sleeve crease lies further in
                    w *= np.interp(ys, [ty, pit], [1.0, 0.925])
                self.lim[:, j] = gaussian_filter1d(w, 6)
            self.ty = ty
            self.sleeves = [self._sleeve(j) for j in (0, 1)]
        else:
            f = [np.flatnonzero(~np.isnan(self.lim[:, j])) for j in (0, 1)]
            for j in (0, 1):
                w = np.interp(ys, f[j], self.lim[f[j], j])
                w[int(y1 - 0.03 * self.H):] = w[int(y1 - 0.03 * self.H)]
                self.lim[:, j] = gaussian_filter1d(w, 4)
        # Lower edge of the torso per position b between the side seams.
        self.hem_b = np.linspace(-1, 1, 81)
        yh = int(y1 - 0.2 * self.H)
        low = []
        for x in np.clip(self.axis + 0.985 * self.hem_b * np.where(self.hem_b < 0, self.lim[yh, 0], self.lim[yh, 1]), 0, mask.shape[1] - 1).astype(int):
            c = np.flatnonzero(self.mask[:, x])
            low.append(c[-1] if len(c) else y0)
        low = np.array(low, float)
        low = np.maximum(low, np.quantile(low, 0.1))
        self.hem_y = gaussian_filter1d(np.minimum(low, y1), 1.5, mode="nearest") - 7
        if garment == "blazer" and view == "front":  # the fronts are cut away at the closure, the sewn panel is straight there
            c = np.abs(self.hem_b)
            self.hem_y = np.where(c < 0.3, self.hem_y[(c >= 0.3) & (c < 0.45)].max(), self.hem_y) - 0.125 * self.H * np.exp(-(c / 0.22) ** 2)
        if garment == "shirt" and view == "back":
            self.hem_y = self.hem_y - 0.03 * self.H
        if garment == "shirt" and view == "front":  # below the front hem the photo shows the inside of the back tail
            self.hem_y = self.hem_y - self.H * (0.06 - 0.025 * np.abs(self.hem_b))

    def _sleeve(self, j):
        """Stations from the shoulder tip to the cuff: centre point, unit normal pointing away from the torso, outer and inner reach."""
        a, b = np.array(self.m["shoulder_tips_px"][j], float), np.array(self.m["cuff_centres_px"][j], float)
        sgn = -1 if j == 0 else 1
        yy, xx = np.mgrid[0:self.mask.shape[0], 0:self.mask.shape[1]]
        reg = self.mask & ((xx - self.axis) * sgn > self.lim[:, j][:, None]) & (yy > a[1] - 0.02 * self.H)
        lab, _ = cc(reg)
        k = lab[int(b[1]) - 25, int(b[0])]
        reg = lab == k
        p = np.c_[np.nonzero(reg)[1], np.nonzero(reg)[0]].astype(float)
        d = (b - p[p[:, 1] < a[1] + 0.12 * self.H].mean(0))
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        n *= np.sign(n[0]) * sgn
        s, t = (p - b) @ d, (p - b) @ n
        g = np.arange(s.min(), s.max() + 1, 4.0)
        lo, hi = np.full(len(g), np.nan), np.full(len(g), np.nan)
        for i, q in enumerate(g):
            x = t[np.abs(s - q) < 3]
            if len(x) > 8:
                lo[i], hi[i] = np.quantile(x, 0.01), np.quantile(x, 0.99)
        ok = ~np.isnan(lo)
        wid = hi - lo
        full = ok & (wid > 0.75 * np.nanmedian(wid))
        first, last = np.flatnonzero(full)[[0, -1]]
        lo, hi = np.interp(g, g[full], lo[full]), np.interp(g, g[full], hi[full])
        return dict(b=b, d=d, n=n, g=g, lo=gaussian_filter1d(lo, 5), hi=gaussian_filter1d(hi, 5), s0=g[0], s1=g[last])

    def torso_xy(self, y, b):
        """b in -1..1 from the image-left to the image-right side seam."""
        q = np.where(b < 0, np.interp(y, np.arange(len(self.lim)), self.lim[:, 0]), np.interp(y, np.arange(len(self.lim)), self.lim[:, 1]))
        return self.axis + (0.88 if self.garment == "shirt" else 0.985) * b * q, y  # the wrinkled shirt has the shadow of the sleeve gap at its edge

    def down(self, top, al, b):
        """Row at fraction al between row top and the hem below position b."""
        return top + al * (np.interp(b, self.hem_b, self.hem_y) - top)

    def sleeve_xy(self, j, a, b):
        """a 0 cap .. 1 cuff edge; b +1 outer (top) seam, -1 underarm seam."""
        s = self.sleeves[j]
        q = s["s0"] + a * (s["s1"] - s["s0"])
        lo, hi = np.interp(q, s["g"], s["lo"]), np.interp(q, s["g"], s["hi"])
        t = (lo + hi) / 2 + 0.95 * b * (hi - lo) / 2
        return s["b"][0] + q * s["d"][0] + t * s["n"][0], s["b"][1] + q * s["d"][1] + t * s["n"][1]

    def sample(self, x, y):
        return cv2.remap(self.rgb, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# --- cloth synthesis --------------------------------------------------------------------------------------------------
def clean_patches(ph, size, n):
    """Squares of plain cloth: far from edges, buttons and pockets, ranked by the energy of their medium-scale structure."""
    y = cv2.cvtColor(ph.rgb, cv2.COLOR_BGR2GRAY)
    band = np.abs(gaussian_filter(y, 3) - gaussian_filter(y, 25)) / (gaussian_filter(y, 25) + 0.02)
    fine = np.abs(gaussian_filter(y, 1.2) - gaussian_filter(y, 5)) / (gaussian_filter(y, 25) + 0.02)  # stitches
    spot = cv2.dilate(cv2.blur(fine.astype(np.float32), (9, 9)), np.ones((size, size), np.uint8))
    ok = cv2.erode(ph.core.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    score = np.where(ok, cv2.blur(band.astype(np.float32), (size, size)) + 0.5 * cv2.dilate(cv2.blur(band.astype(np.float32), (size // 6, size // 6)), np.ones((size, size), np.uint8)) + spot, np.inf)
    out = []
    for _ in range(n):
        i = np.unravel_index(np.argmin(score), score.shape)
        if not np.isfinite(score[i]):
            break
        out.append(i)
        r = size // 3
        score[max(i[0] - r, 0):i[0] + r, max(i[1] - r, 0):i[1] + r] = np.inf
    return out


def quilt(ph, h, w, rng):
    """Image quilting (Efros-Freeman) from clean patches; the light field of each patch is removed, so wrinkles do not repeat."""
    S = 150 if ph.garment != "shirt" else 120
    centres = clean_patches(ph, S, 14 if ph.garment != "shirt" else 5)
    ex = []
    for cy, cx in centres:
        p = ph.rgb[cy - S // 2:cy + S // 2, cx - S // 2:cx + S // 2]
        low = np.dstack([gaussian_filter(p[..., c], 14 if ph.garment != "shirt" else 6, mode="reflect") for c in range(3)])
        ex.append(p / (low + 1e-3))
    mean = np.median(ph.rgb[ph.core], 0)
    B, O = 72, 24
    st = B - O
    out = np.zeros((h + B, w + B, 3), np.float32)
    for y in range(0, h + 1, st):
        for x in range(0, w + 1, st):
            best = None
            for _ in range(24):
                e = ex[rng.integers(len(ex))]
                i, j = rng.integers(0, S - B, 2)
                c = e[i:i + B, j:j + B]
                cost = (((c[:O] - out[y:y + O, x:x + B]) ** 2).sum() if y else 0) + (((c[:, :O] - out[y:y + B, x:x + O]) ** 2).sum() if x else 0)
                if best is None or cost < best[0]:
                    best = cost, c
            c = best[1]
            al = np.ones((B, B), np.float32)
            old = out[y:y + B, x:x + B]
            for ax in ([0] if y else []) + ([1] if x else []):
                e = ((c - old) ** 2).sum(2)
                e = e[:O] if ax == 0 else e[:, :O].T
                D = e.copy()  # minimum-error cut, O x B
                for k in range(1, B):
                    pr = np.minimum(np.minimum(np.r_[np.inf, D[:-1, k - 1]], D[:, k - 1]), np.r_[D[1:, k - 1], np.inf])
                    D[:, k] += pr
                cut = np.empty(B, int)
                cut[-1] = D[:, -1].argmin()
                for k in range(B - 2, -1, -1):
                    lo = max(cut[k + 1] - 1, 0)
                    cut[k] = lo + D[lo:cut[k + 1] + 2, k].argmin()
                q = np.clip(np.arange(O)[:, None] - cut[None] + 0.5, 0, 1)
                if ax == 0:
                    al[:O] = np.minimum(al[:O], q)
                else:
                    al[:, :O] = np.minimum(al[:, :O], q.T)
            out[y:y + B, x:x + B] = old * (1 - al[..., None]) + c * al[..., None]
    out = out[:h, :w]
    return np.clip(out / out.mean((0, 1)) * mean, 0, 1), len(centres)


# --- panels -----------------------------------------------------------------------------------------------------------
def part_of(name):
    side = "back" if name.endswith(("_b", "_back")) or "btorso" in name or "_back_" in name else "front"
    lr = "left" if "left" in name else "right" if "right" in name else ""
    kind = ("cuff" if name.startswith("sl_") else "sleeve" if "sleeve" in name else "torso" if "torso" in name else "collar" if "collar" in name or "hood" in name
            else "waistband" if name.startswith("wb") else "skirt")
    return kind, side, lr


def panels(lab, flat):
    """Affine map raster -> flat pattern position (cm) per panel. The pieces are rigid, so the fit is exact and also valid in the padding."""
    out = []
    for i in np.unique(lab[lab > 0]):
        islands, n = cc(lab == i)
        for k in range(1, n + 1):
            s = islands == k
            if s.sum() < 60:
                continue
            r, c = np.nonzero(s)
            X = np.c_[r, c, np.ones(len(r))]
            inner = distance_transform_edt(s)[r, c] > 2
            A, *_ = np.linalg.lstsq(X[inner], flat[r, c][inner], rcond=None)
            err = np.abs(X[inner] @ A - flat[r, c][inner]).max()
            kind, side, lr = part_of(NAMES[i - 1])
            out.append(dict(name=NAMES[i - 1], kind=kind, side=side, lr=lr, mask=s, A=A, err=float(err), P=X @ A, cm=float(np.linalg.norm(A[0]))))
    return out


def edge_profile(q, x, step=1.0):
    """Largest and smallest x per slab of q (cm)."""
    g = np.arange(q.min(), q.max() + step, step)
    i = np.clip(np.round((q - g[0]) / step).astype(int), 0, len(g) - 1)
    hi, lo = np.full(len(g), -np.inf), np.full(len(g), np.inf)
    np.maximum.at(hi, i, x), np.minimum.at(lo, i, x)
    ok = np.isfinite(hi)
    return g, np.interp(g, g[ok], lo[ok]), np.interp(g, g[ok], hi[ok])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--garment", choices=list(FABRIC), required=True)
    ap.add_argument("--mode", choices=["front_only", "front_back"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--grade", help="report of prepare_top.py: the torso below the armpit was lengthened")
    a = ap.parse_args()
    S = a.size
    meta = json.load(open(f"{SHARED}/garment_meta.json"))
    z = np.load(a.stem + "_gim.npz")
    lab, flat = z["label"], np.load(a.stem + "_flat.npz")["flat"]
    P = sorted(panels(lab, flat), key=lambda p: p["kind"] == "collar")  # collars last: they continue the photo of the torso
    gr_ = json.load(open(a.grade)) if a.grade else None
    ya, ky = (gr_["armpit_flat_y_cm"], gr_["stretch_below_armpit"]) if gr_ else (0, 1)

    def graded(X):
        X = X.copy()
        X[..., 1] = np.where(X[..., 1] < ya, ya - (ya - X[..., 1]) * ky, X[..., 1])
        return X
    for p in P:
        if gr_ and p["kind"] == "torso":
            p["P"] = graded(p["P"])
    ph = {"front": Photo(a.garment, "front", meta)}
    if a.mode == "front_back":
        ph["back"] = Photo(a.garment, "back", meta)
    rng = np.random.default_rng(0)
    rep = {"mode": a.mode, "panels": [{k: p[k] for k in ("name", "kind", "side", "cm")} | {"affine_error_cm": round(p["err"], 3)} for p in P]}

    # Local coordinates of every part, from the flat pieces.
    # up: world vertical. Sleeves: the long direction of the piece, away from the torso.
    frames = {}
    for side in ("front", "back"):
        t = [p for p in P if p["kind"] in ("torso", "skirt") and p["side"] == side]
        if t:
            q = np.concatenate([p["P"] for p in t])
            g, lo, hi = edge_profile(q[:, 1], q[:, 0])
            frames[side] = dict(g=g, lo=gaussian_filter1d(lo, 1), hi=gaussian_filter1d(hi, 1), top=q[:, 1].max(), bottom=q[:, 1].min(), q=q)
            if t[0]["kind"] == "torso":
                up = q[q[:, 1] > q[:, 1].max() - 0.35 * np.ptp(q[:, 1])]
                k = np.argmax(up[:, 1] + 0.8 * np.abs(up[:, 0] - np.median(q[:, 0])))
                frames[side]["tip"] = float(up[k, 1])
    # px per cm of the photo, from the torso width; the same scale serves the synthetic cloth.
    f = frames["front"]
    ref = ph["front"]
    mid = 0.3 * f["top"] + 0.7 * f["bottom"]
    wcm = np.interp(mid, f["g"], f["hi"]) - np.interp(mid, f["g"], f["lo"])
    ymid = int(ref.y0 + 0.7 * ref.H)
    ppc = float(ref.lim[ymid].sum() / wcm)
    rep["photo_px_per_cm"] = round(ppc, 2)
    syn = None
    if a.mode == "front_only" or any(p["kind"] == "collar" for p in P):
        syn, k = quilt(ref, 1100, 1500, rng)
        rep["clean_patches_for_synthesis"] = k

    def cloth(x, y):
        """Synthetic cloth at pattern position x, y (cm), mirrored repeat."""
        return cv2.remap(syn, (x * ppc).astype(np.float32), (y * ppc).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    col = np.zeros((S, S, 3), np.float32)
    height = np.zeros((S, S), np.float32)
    done = np.zeros((S, S), bool)
    k = S // GRID
    seams = {}
    cells, near_neck = [], {}
    xyz = z["gim"][..., :3].astype(np.float32) * 400 - 200  # sewn position in cm, y up
    if gr_:
        xyz[..., 1] = np.where(xyz[..., 1] < gr_["armpit_3d_y_cm"], gr_["armpit_3d_y_cm"] - (gr_["armpit_3d_y_cm"] - xyz[..., 1]) * ky, xyz[..., 1])
    for p in P:
        r, c = np.nonzero(p["mask"])
        r0, r1, c0, c1 = max(r.min() - 4, 0), min(r.max() + 5, GRID), max(c.min() - 4, 0), min(c.max() + 5, GRID)
        gr, gc_ = np.mgrid[r0 * k:r1 * k, c0 * k:c1 * k]
        u, v = (gr + 0.5) / k, (gc_ + 0.5) / k
        X = np.stack([u, v, np.ones_like(u)], -1) @ p["A"]
        if gr_ and p["kind"] == "torso":
            X = graded(X)
        near = distance_transform_edt(~p["mask"][r0:r1, c0:c1]) < 3.5
        near = cv2.resize(near.astype(np.uint8), (gr.shape[1], gr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        side, kind = p["side"], p["kind"]
        src = ph.get(side)
        if kind in ("torso", "skirt", "waistband"):
            F = frames[side]
            y, x = X[..., 1], X[..., 0]
            lo, hi = np.interp(y, F["g"], F["lo"]), np.interp(y, F["g"], F["hi"])
            if kind == "waistband":
                qx, qy = p["P"][:, 0], p["P"][:, 1]
                lo, hi = qx.min(), qx.max()
                t = (qy.max() - y) / np.ptp(qy)
            mid = (lo + hi) / 2
            b = np.clip((x - mid) / (hi - lo) * 2, -1.03, 1.03)
            al = (F["top"] - y) / (F["top"] - F["bottom"])
            if side == "back":
                b = -b  # seen from behind
            if src is not None:
                wb0, wb = 0.061, 0.071  # the seam shadow of the photo lies between: the panel edge gets its own groove
                if kind == "waistband":
                    yy = src.y0 + (0.032 + (wb0 - 0.032) * t) * src.H
                elif kind == "skirt":
                    has = any(q["kind"] == "waistband" for q in P)
                    yy = src.down(src.y0 + wb * has * src.H, al, b)
                else:
                    yy = src.down(src.ty, (F["tip"] - y) / (F["tip"] - F["bottom"]), b)
                xx, yy = src.torso_xy(np.clip(yy, src.y0 + 6, src.y1), b)
                im = src.sample(xx, yy)
                if kind == "torso":
                    r_, c_ = np.nonzero(p["mask"][r0:r1, c0:c1])
                    at = lambda M: M[r_ * k + k // 2, c_ * k + k // 2]
                    near_neck.setdefault(side, []).append(np.c_[xyz[r_ + r0, c_ + c0], at(xx), at(yy)])
            else:
                im = cloth(x - q0 if (q0 := frames[side]["q"][:, 0].min()) else x, F["top"] - y + (10 if kind == "waistband" else 0))
            key = ("trunk" if kind != "waistband" else "wb", side)
            coord = (al if kind != "waistband" else np.clip(t, 0, 1), b if side == "front" else -b)
        elif kind in ("sleeve", "cuff"):
            grp = [q for q in P if q["kind"] in ("sleeve", "cuff") and q["side"] == side and q["lr"] == p["lr"]]
            sl = next(q for q in grp if q["kind"] == "sleeve")
            q = sl["P"]
            m = q.mean(0)
            w, V = np.linalg.eigh(np.cov((q - m).T))
            d = V[:, 2] * np.sign(V[0, 2] * (1 if p["lr"] == "left" else -1))
            n = np.cross([0, 0, 1.0], d)
            n /= np.linalg.norm(n)
            n *= np.sign(n[1])  # up: towards the top seam
            s_all = np.concatenate([(o["P"] - m) @ d for o in grp])
            cuff_len = sum(np.ptp((o["P"] - m) @ d) for o in grp if o["kind"] == "cuff")
            slo, shi = ((q - m) @ d).min(), ((q - m) @ d).max()
            tot = shi - slo + cuff_len
            own = (p["P"] - m) @ d
            s = (X - m) @ d
            al = (s - slo) / tot if kind == "sleeve" else (shi - slo + s - own.min()) / tot
            g, lo, hi = edge_profile(own, (p["P"] - m) @ n)
            t = (X - m) @ n
            lo, hi = np.interp(s, g, gaussian_filter1d(lo, 2)), np.interp(s, g, gaussian_filter1d(hi, 2))
            b = np.clip((t - (lo + hi) / 2) / (hi - lo) * 2, -1.03, 1.03)
            if src is not None:
                # image-left sleeve: the wearer's right in the front view, the left in the back view
                j = (0 if p["lr"] == "right" else 1) if side == "front" else (0 if p["lr"] == "left" else 1)
                im = src.sample(*src.sleeve_xy(j, np.clip(al, 0.0, 0.992), b))
            else:
                im = cloth(t + 40, s + 60 + (30 if p["lr"] == "left" else 0))
            key, coord = ("sleeve_" + p["lr"], side), (al, b)
        else:  # collar: plain cloth, its shape comes from the pattern
            im = cloth(X[..., 0] + 60, X[..., 1] - p["P"][:, 1].min())
            if side in near_neck:
                # The predicted collar is a flat band in the neckline. It shows what the photo shows at its sewn place, seen from the front (or back).
                T = np.concatenate(near_neck[side])
                own = xyz[p["mask"]]
                near_t = cKDTree(own[::4]).query(T[:, :3])[0] < 5
                if near_t.sum() > 200:
                    M, *_ = np.linalg.lstsq(np.c_[T[near_t, :2], np.ones(near_t.sum())], T[near_t, 3:], rcond=None)
                    pos = fill_out(xyz, p["mask"])[r0:r1, c0:c1]
                    pos = cv2.GaussianBlur(cv2.resize(pos, gr.shape[::-1], interpolation=cv2.INTER_LINEAR), (0, 0), k)
                    xx, yy = np.moveaxis(pos[..., :2] @ M[:2] + M[2], -1, 0)
                    im = src.sample(xx, np.clip(yy, src.y0 + 6, src.y1))
            key, coord = ("collar", side), (np.zeros_like(u), np.zeros_like(u))
        if kind in ("torso", "skirt", "waistband") and src is not None:
            # Broad fold shading of the photo ends at the side seam, where the other photo knows nothing of it: fade it out there. Weave and small creases stay.
            per_cm = k / p["cm"]
            L = np.log(cv2.cvtColor(np.clip(im, 0.004, 1).astype(np.float32), cv2.COLOR_BGR2GRAY)) * near
            W = near.astype(np.float32)
            blur = lambda sigma: cv2.GaussianBlur(L, (0, 0), sigma * per_cm) / np.maximum(cv2.GaussianBlur(W, (0, 0), sigma * per_cm), 1e-3)
            w = np.clip((np.abs(b) - 0.6) / 0.28, 0, 1)
            im = np.clip(im * np.exp(-(w * w * (3 - 2 * w)) * (blur(0.8) - blur(7)))[..., None], 0, 1)
        cells.append(dict(p=p, box=(r0 * k, r1 * k, c0 * k, c1 * k), near=near, im=im, key=key, a=np.clip(coord[0], 0, 1), b=np.clip(coord[1], -1, 1), X=X))

    # Colour continuity: low-frequency colour just inside the seam, front against back; each side moves half of the way, fading inwards.
    bins = 40
    table = {}
    for cell in cells:
        kd, side = cell["key"]
        inside = cv2.resize(cell["p"]["mask"][cell["box"][0] // k:cell["box"][1] // k, cell["box"][2] // k:cell["box"][3] // k].astype(np.uint8), cell["a"].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        for e in (-1, 1):
            s = inside & (cell["b"] * e > 0.80)
            if s.sum() < 50:
                continue
            i = np.minimum((cell["a"][s] * bins).astype(int), bins - 1)
            t = table.setdefault((kd, e), {}).setdefault(side, [np.zeros((bins, 3)), np.zeros(bins)])
            np.add.at(t[0], i, np.log(np.clip(cell["im"][s], 0.004, 1))), np.add.at(t[1], i, 1)
    diff = {}
    for q, t in table.items():
        if len(t) == 2:
            mean = {}
            for s, (x, n) in t.items():
                ok = n > 20
                x = np.stack([np.interp(np.arange(bins), np.flatnonzero(ok), x[ok, c] / n[ok]) for c in range(3)], 1)
                mean[s] = gaussian_filter1d(x, 1.5, axis=0, mode="nearest")
            diff[q] = mean["back"] - mean["front"]
    rep["seam_log_colour_gap_before"] = {f"{q[0]}_{'left' if q[1] > 0 else 'right'}": round(float(np.abs(d).mean()), 4) for q, d in diff.items()}
    for cell in cells:
        kd, side = cell["key"]
        g = np.zeros(cell["a"].shape + (3,), np.float32)
        for e in (-1, 1):
            if (kd, e) in diff:
                w = np.clip((cell["b"] * e - 0.25) / 0.6, 0, 1)
                w = w * w * (3 - 2 * w)
                d = np.stack([np.interp(cell["a"] * bins - 0.5, np.arange(bins), diff[kd, e][:, c]) for c in range(3)], -1)
                g += (0.5 if side == "front" else -0.5) * w[..., None] * d
        im = np.clip(cell["im"] * np.exp(g), 0, 1).astype(np.float32)
        # Relief: photo detail between yarn scale and drape scale, and a stitched groove along every panel edge.
        px = cell["p"]["cm"] / k * 10  # mm per texel
        y = np.log(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) + 0.02)
        h = RELIEF[a.garment] * np.clip(gaussian_filter(y, 0.5 / px) - gaussian_filter(y, 9.0 / px), -0.5, 0.35)
        big = cv2.resize(cell["p"]["mask"][cell["box"][0] // k:cell["box"][1] // k, cell["box"][2] // k:cell["box"][3] // k].astype(np.float32), h.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
        dist = distance_transform_edt(big) * px
        h = h - 0.35 * np.exp(-(dist / 1.3) ** 2)
        r0, r1, c0, c1 = cell["box"]
        gy, gx = np.gradient(h.astype(np.float32), px)
        put = cell["near"] & ~done[r0:r1, c0:c1]
        col[r0:r1, c0:c1][put] = im[put]
        height[r0:r1, c0:c1][put] = 1
        N = np.dstack([-gy, -gx, np.ones_like(gx)])
        seams.setdefault("n", np.dstack([np.zeros((S, S), np.float32)] * 2 + [np.ones((S, S), np.float32)]))[r0:r1, c0:c1][put] = N[put]
        done[r0:r1, c0:c1] |= put
    n = seams["n"] / np.linalg.norm(seams["n"], axis=2, keepdims=True)
    i = distance_transform_edt(~done[::4, ::4], return_distances=False, return_indices=True)
    bg = cv2.resize(col[::4, ::4][i[0], i[1]], (S, S), interpolation=cv2.INTER_LINEAR)
    col = np.where(done[..., None], col, bg)

    # OBJ UV of the official exporter: u = raster row / 512, v = raster column / 512. Image row 0 is v = 1.
    to_img = lambda t: t.transpose(1, 0, 2)[::-1]
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(f"{a.out}/base_color.png", np.round(to_img(col) * 255).astype(np.uint8))
    # Tangent = +u = raster row, bitangent = +v = raster column.
    cv2.imwrite(f"{a.out}/normal.png", np.round((to_img(n)[..., ::-1] * 0.5 + 0.5) * 255).astype(np.uint8))
    rep["mm_per_texel"] = round(P[0]["cm"] / k * 10, 3)
    json.dump(rep, open(f"{a.out}/bake_report.json", "w"), indent=1)
    print(json.dumps({x: rep[x] for x in rep if x != "panels"}))


if __name__ == "__main__":
    main()
