#!/usr/bin/env python3
"""TRELLIS.2 tee -> open, sewn overfit shell hanging on the GNM mannequin. Front photo data only. GPU (Warp), trellis2 env.

  build_shell.py --ovoxel raw/seed42/ovoxel.pt --out outputs/track_a/shell [--stop-after panels|start]

1 height maps of the raw surface seen from the front and from behind (panels.py)
2 outline with its own corners (neck, sleeve tip, cuff, armpit, hem); front neck and front hem are where the front layer really ends
3 each panel is lifted to 3D and flattened with LSCM + ARAP: the flat shape is the UV chart and the domain for even remeshing
4 uniform scale plus a small widening, moved over the body, then settled under gravity (drape.py). Rest lengths and rest fold angles
  are those of the TRELLIS.2 surface, so its own folds stay; contact offset 4 mm at the shoulders, an air layer elsewhere.
Writes shell.npz (coarse web mesh inside the dense mesh), maps.npz, shell_report.json."""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import scipy.sparse as sp
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drape  # noqa: E402
import panels as pn  # noqa: E402
from uv_bake import covered, lscm  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
# metres, except widen (factor) and neck_drop (share of the height; the front photo shows 0.081)
P = dict(height=0.690, widen=1.10, step=0.0100, fine=0.006, neck_drop=0.100, under_sleeve=0.065)


class Body:
    def __init__(self):
        z = np.load(f"{GB}/outputs/mannequin/mannequin_presets.npz")
        self.v = z["base"].astype(float)
        q = z["quads"][z["skin_exterior"][z["quads"]].all(1)]
        self.t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.names, self.dom = [str(x) for x in z["joint_names"]], z["dominant_joint"]
        self.s = np.unique(q)
        self.J = dict(zip(self.names, z["joints_base"]))


# --- outline ----------------------------------------------------------------------------------------------------------
def outline(on):
    """Silhouette as a closed polyline in units (x right, z up)."""
    m = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    return np.stack([(c[:, 0] + 0.5) / pn.PX - 0.5, 0.5 - (c[:, 1] + 0.5) / pn.PX], 1)


def arc(c, i, j):
    """Outline from i to j the short way round."""
    a = c[i:j + 1] if i <= j else np.concatenate([c[i:], c[:j + 1]])
    b = c[j:i + 1][::-1] if j <= i else np.concatenate([c[j:], c[:i + 1]])[::-1]
    return a if len(a) < len(b) else b


def corners(c):
    """Corner indices per side, from the shape alone."""
    lo, hi = c.min(0), c.max(0)
    H, mx = hi[1] - lo[1], (lo[0] + hi[0]) / 2
    out = {}
    for S, sg in (("L", -1), ("R", 1)):
        x, z = (c[:, 0] - mx) * sg, c[:, 1]
        far = lambda sel, a, b: int(np.where(sel, a * x + b * z, -9).argmax())
        up = z > hi[1] - 0.12 * H
        out[S + "hps"] = far(up & (x > 0) & (x < 0.28 * H), 0.42, 0.91)
        out[S + "tip"] = far(z > lo[1] + 0.45 * H, 1.0, 0.25)
        out[S + "hem"] = far(z < lo[1] + 0.1 * H, 1.0, -1.0)
        a = arc(c, out[S + "tip"], out[S + "hem"])
        # armpit: the outline point closest to the body axis in the upper part, above the side seam
        ax, az = (a[:, 0] - mx) * sg, a[:, 1]
        k = np.flatnonzero(az > lo[1] + 0.35 * H)
        pit = a[k[np.argmin(ax[k] - 0.25 * az[k])]]
        out[S + "pit"] = int(np.linalg.norm(c - pit, axis=1).argmin())
        b = arc(c, out[S + "tip"], out[S + "pit"])
        bx, bz = (b[:, 0] - mx) * sg, b[:, 1]
        out[S + "cuf"] = int(np.linalg.norm(c - b[np.argmin(bz - 0.35 * bx)], axis=1).argmin())
    return out


def soft(p, n):
    """Smooth a polyline, ends fixed."""
    if len(p) < 5:
        return p
    a = p[0] + (p[-1] - p[0]) * np.linspace(0, 1, len(p))[:, None]
    r = p - a
    k = len(p) - 1
    e = np.concatenate([-r[::-1][:-1], r, -r[::-1][1:]])  # odd extension: the filter leaves the ends exactly where they are
    out = a + gaussian_filter1d(e, n, axis=0, mode="nearest")[k:2 * k + 1]
    out[0], out[-1] = p[0], p[-1]
    return out


def trim(on, V, c, lm):
    """Cut hem and cuffs straight where BOTH layers exist. Beyond that line a view looks into the opening and sees the other layer."""
    T = cv2.medianBlur(np.where(V["front"]["on"] & V["back"]["on"], V["back"]["y"] - V["front"]["y"], 0).astype(np.float32), 5)
    look = lambda q: T[np.clip(((0.5 - q[..., 1]) * pn.PX).astype(int), 0, pn.PX - 1), np.clip(((q[..., 0] + 0.5) * pn.PX).astype(int), 0, pn.PX - 1)]
    gx, gz = np.meshgrid((np.arange(pn.PX) + 0.5) / pn.PX - 0.5, 0.5 - (np.arange(pn.PX) + 0.5) / pn.PX)
    d, cuts = np.linspace(0, 0.09, 181), {}
    keep = on.copy()
    mid = c.mean(0)
    for n, i, j, lim in (("hem", "Lhem", "Rhem", 9), ("Lcuff", "Ltip", "Lcuf", "Lpit"), ("Rcuff", "Rtip", "Rcuf", "Rpit")):
        a, b = c[lm[i]], c[lm[j]]
        nn = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        nn = nn if nn @ (a - mid) > 0 else -nn  # out of the cloth
        w = np.linspace(0.12, 0.88, 60)[:, None]
        t = look((a + (b - a) * w)[:, None] - d[None, :, None] * nn)
        ref = np.median(t[:, -60:], 1, keepdims=True)
        first = np.array([d[np.flatnonzero(~q)[-1]] if (~q).any() else 0 for q in t > 0.5 * ref])  # last depth that is not two full layers
        cut = float(np.quantile(first, 0.9)) + 0.005
        if n != "hem":  # corners always look like one layer; keep at least 0.022 of cloth below the armpit
            cut = min(cut, float(nn @ (c[lm[j]] - c[lm[lim]])) - 0.022)
        cuts[n] = round(cut, 4)
        out = (gx - a[0]) * nn[0] + (gz - a[1]) * nn[1] > -cut
        if n != "hem":
            out &= (gx - c[lm[lim], 0]) * np.sign(nn[0]) > 0
        keep &= ~out
    return keep, cuts


def front_edges(V, c, lm):
    """Rows where the front layer ends at the neck and at the hem. Beyond them a view from the front shows the inside of the back."""
    H = np.ptp(c[:, 1])
    on = V["front"]["on"] & V["back"]["on"]
    T = np.where(on, V["back"]["y"] - V["front"]["y"], 0)
    T = cv2.medianBlur(T.astype(np.float32), 5)
    row = lambda z: int((0.5 - z) * pn.PX)
    col = lambda x: int((x + 0.5) * pn.PX)
    neck, hem = [], []
    xs = np.linspace(c[lm["Lhps"], 0], c[lm["Rhps"], 0], 121)[4:-4]
    for x in xs:
        t = T[:, col(x)]
        r0, r1 = row(c[:, 1].max()), row(c[:, 1].max() - 0.22 * H)
        k = np.flatnonzero(t[r0:r1] > 0.5 * np.median(t[r1:r1 + 60]))
        neck.append((x, 0.5 - (r0 + k[0]) / pn.PX if len(k) else np.nan))
    a, b = c[lm["Lhem"], 0], c[lm["Rhem"], 0]
    for x in np.linspace(a, b, 161)[6:-6]:
        t = T[:, col(x)]
        r1, r0 = row(c[:, 1].min()) + 2, row(c[:, 1].min() + 0.15 * H)
        k = np.flatnonzero(t[r0:r1] > 0.5 * np.median(t[r0 - 60:r0]))
        hem.append((x, 0.5 - (r0 + k[-1]) / pn.PX if len(k) else np.nan))
    return np.array(neck), np.array(hem)


# --- flattening -------------------------------------------------------------------------------------------------------
def arap(v, f, u, n=25):
    """As-rigid-as-possible flattening (Liu 2008), started from u. Lengths of the 3D surface are kept as well as possible."""
    a, b = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    la = np.maximum(np.linalg.norm(a, axis=1), 1e-9)
    X = np.stack([np.zeros((len(f), 2)), np.c_[la, 0 * la], np.c_[(a * b).sum(1) / la, np.linalg.norm(np.cross(a, b), axis=1) / la]], 1)
    I, J, W, D = [], [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        p, q = X[:, i] - X[:, k], X[:, j] - X[:, k]
        cot = np.clip((p * q).sum(1) / np.maximum(np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]), 1e-12), 0.02, 20)
        I.append(f[:, i]), J.append(f[:, j]), W.append(cot), D.append(X[:, i] - X[:, j])
    I, J, W, D, T = np.concatenate(I), np.concatenate(J), np.concatenate(W), np.concatenate(D), np.tile(np.arange(len(f)), 3)
    m = len(v)
    A = sp.coo_matrix((np.r_[W, W, -W, -W], (np.r_[I, J, I, J], np.r_[I, J, J, I])), (m, m)).tocsc() + sp.identity(m) * 1e-9
    lu = splu(A.tocsc())
    for _ in range(n):
        e = u[I] - u[J]
        S = np.zeros((len(f), 2, 2))
        np.add.at(S, T, W[:, None, None] * e[:, :, None] * D[:, None, :])
        th = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])[T]
        r = np.stack([np.cos(th) * D[:, 0] - np.sin(th) * D[:, 1], np.sin(th) * D[:, 0] + np.cos(th) * D[:, 1]], 1) * W[:, None]
        rhs = np.zeros((m, 2))
        np.add.at(rhs, I, r), np.add.at(rhs, J, -r)
        u = lu.solve(rhs)
    s = np.linalg.norm(u[I] - u[J], axis=1) / np.maximum(np.linalg.norm(D, axis=1), 1e-9)
    return u, s


def chart_start(p3, t):
    """LSCM, turned upright and not mirrored."""
    u0 = lscm(p3, t)
    a2 = u0[t]
    if ((a2[:, 1, 0] - a2[:, 0, 0]) * (a2[:, 2, 1] - a2[:, 0, 1]) - (a2[:, 1, 1] - a2[:, 0, 1]) * (a2[:, 2, 0] - a2[:, 0, 0])).sum() < 0:
        u0[:, 1] *= -1
    q0, q1 = u0 - u0.mean(0), p3[:, [0, 2]] - p3[:, [0, 2]].mean(0)
    U_, _, Vt = np.linalg.svd(q0.T @ q1)
    return q0 @ (U_ @ np.diag([1, np.sign(np.linalg.det(U_ @ Vt))]) @ Vt)


def crossings(p):
    """Number of times a closed polyline crosses itself."""
    a, b = p, np.roll(p, -1, 0)
    side = lambda o, d, q: (d[:, None, 0] - o[:, None, 0]) * (q[None, :, 1] - o[:, None, 1]) - (d[:, None, 1] - o[:, None, 1]) * (q[None, :, 0] - o[:, None, 0])
    s1, s2 = side(a, b, a), side(a, b, b)
    x = (s1 * s2 < 0) & ((s1 * s2).T < 0)
    return int(x.sum() // 2)


def locate(u, f, q, res=3000):
    """Triangle and barycentrics of points q in a flat triangulation."""
    lo, k = u.min(0), (res - 4) / np.ptp(u, 0).max()
    t = torch.from_numpy(((u - lo) * k + 1).astype(np.float32)).cuda()
    F = torch.from_numpy(f).long().cuda()
    fid = torch.full((res * res,), -1, dtype=torch.long, device="cuda")
    for p, i, _ in covered(t[F], F, res):
        fid[p] = i
    g = fid.view(res, res).cpu().numpy()
    if (g < 0).any():
        _, lab = cv2.distanceTransformWithLabels((g < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(lab.max() + 1, np.int64)
        src[lab[g >= 0]] = g[g >= 0]
        g = src[lab]
    p = np.clip(np.round((q - lo) * k + 1).astype(int), 0, res - 1)
    i = g[p[:, 1], p[:, 0]]
    a, b, c = (u[f[i, j]] for j in range(3))
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    w1 = ((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (q[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / d
    w2 = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[:, 0] - a[:, 0])) / d
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    return i, w / w.sum(1, keepdims=True)


# --- panels -----------------------------------------------------------------------------------------------------------
def build(a):
    t0 = time.time()
    rep = {"parameters_m": P}
    v, f, attr, h = pn.load(a.ovoxel)
    V = pn.views(v, f, attr, h)
    del v, f
    lum = lambda c: c[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    rep["raw_dark_share_pct"] = {k: round(100 * float((lum(V[k]["col"])[V[k]["on"]] < 0.45).mean()), 3) for k in V}
    on = V["front"]["on"] | V["back"]["on"]
    c = outline(on)
    lm = corners(c)
    raw_h = float(np.ptp(c[:, 1]))
    rep["raw_size_units"] = [round(float(np.ptp(c[:, 0])), 4), round(raw_h, 4)]
    on, rep["trim_units"] = trim(on, V, c, lm)
    c = outline(on)
    lm = corners(c)
    H = float(np.ptp(c[:, 1]))
    rep["corners"] = {k: c[i].round(3).tolist() for k, i in lm.items()}
    s = P["height"] / H
    # Seam lines, both panels: top (neck to sleeve tip), under (cuff to armpit), side (armpit to hem).
    seams = {}
    for S in "LR":
        for n, i, j in (("top", "hps", "tip"), ("under", "cuf", "pit"), ("side", "pit", "hem")):
            seams[S + n] = soft(arc(c, lm[S + i], lm[S + j]), 14)
    opens = {}
    nk, _ = front_edges(V, c, lm)
    t = np.linspace(-1, 1, 200)[:, None]
    a_, b_ = c[lm["Lhps"]], c[lm["Rhps"]]
    neck = (a_ + b_) / 2 + (b_ - a_) / 2 * t - np.c_[0 * t, P["neck_drop"] * H * (1 - np.abs(t) ** 2.0)]  # crew curve
    rep["raw_front_neck_drop_over_height"] = round(float((a_[1] + b_[1]) / 2 - np.nanquantile(nk[:, 1], 0.1)) / raw_h, 4)
    opens["front"] = {"hem": soft(arc(c, lm["Lhem"], lm["Rhem"]), 30), "neck": neck[::-1]}
    opens["back"] = {"hem": soft(arc(c, lm["Lhem"], lm["Rhem"]), 30), "neck": soft(arc(c, lm["Rhps"], lm["Lhps"]), 20)}
    for k in opens:
        for S in "LR":
            opens[k][S + "cuff"] = soft(arc(c, lm[S + "tip"], lm[S + "cuf"]), 14)

    # Sleeves: the straight cut shortens them; the part below the armpit gets its length back, evenly and only along the sleeve.
    sl = {}
    for S, sg in (("L", -1), ("R", 1)):
        pit, cuf, tip = (c[lm[S + k]] for k in ("pit", "cuf", "tip"))
        nn = np.array([(cuf - tip)[1], -(cuf - tip)[0]]) / np.linalg.norm(cuf - tip)
        nn = nn if nn[0] * sg > 0 else -nn
        tu = float(nn @ (cuf - pit))
        sl[S] = (sg, pit, nn, tu, max(0.0, P["under_sleeve"] / s - tu), abs(cuf[0] - pit[0]))
    rep["sleeve_under_length_mm_before_after"] = {S: [round(1000 * s * q[3], 1), round(1000 * s * (q[3] + q[4]), 1)] for S, q in sl.items()}

    def longer(p):
        out = p.copy()
        for sg, pit, nn, tu, E, wx in sl.values():
            k = np.clip(((p - pit) @ nn + 0.10) / (0.10 + tu), 0, 1) * np.clip((p[:, 0] - pit[0]) * sg / max(wx, 1e-4), 0, 1)
            out += (E * k)[:, None] * nn
        return out

    order = ["Ltop", "Lcuff", "Lunder", "Lside", "hem", "Rside", "Runder", "Rcuff", "Rtop", "neck"]
    M, YS = {}, {}
    for k in ("front", "back"):
        YS[k] = pn.smooth(V[k]["y"], V[k]["on"], 0.0035 * pn.PX)
    mid = (YS["front"] + YS["back"]) / 2
    fine = P["fine"] / s
    for k in ("front", "back"):
        segs, tag = [], []
        for n in order:
            q = opens[k][n] if n in opens[k] else seams[n]
            q = q[::-1] if n in ("Rside", "Runder", "Rcuff", "Rtop") else q
            q = pn.resample(q, fine)
            segs.append(q[:-1]), tag.extend([n] * (len(q) - 1))
        loop, tag = np.concatenate(segs), np.array(tag)
        p, t = pn.mesh_panel(loop, fine)
        y = pn.at(YS[k], *p.T)
        seam = np.isin(tag, list(seams))
        first = np.r_[True, tag[1:] != tag[:-1]]
        sew = seam | first  # the first point of an open edge is the end of a seam
        y[:len(loop)][sew] = pn.at(mid, *loop[sew].T)
        q = longer(p)
        p3 = np.stack([q[:, 0] * P["widen"], y, q[:, 1]], 1) * s
        # The chart only has to be free of overlaps (lengths come from p3). A deep armpit does not fit flat: use less of its depth then.
        for relief in (1.0, 0.85, 0.7, 0.55, 0.4):
            flat = p3 * [1, relief, 1]
            u, st = arap(flat, t, chart_start(flat, t))
            x = crossings(u[:len(loop)])
            if not x:
                break
        rep[f"chart_{k}"] = {"depth_used": relief, "outline_crossings": x}
        st = np.linalg.norm(u[t[:, [0, 1, 2]]] - u[t[:, [1, 2, 0]]], axis=2) / np.maximum(np.linalg.norm(p3[t[:, [0, 1, 2]]] - p3[t[:, [1, 2, 0]]], axis=2), 1e-9)
        x = u[t]
        cr = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0])
        rep[f"flatten_{k}"] = {"triangles": len(t), "flipped": int((cr <= 0).sum()), "length_ratio_p1_p50_p99": np.quantile(st, [0.01, 0.5, 0.99]).round(3).tolist()}
        M[k] = dict(p=p, p3=p3, u=u, t=t, tag=tag, n=len(loop))
    # Even remeshing in the flat shape. Both panels take the same points on every seam.
    out = {}
    for k in ("front", "back"):
        m, segs, tag = M[k], [], []
        for n in order:
            run = lambda q: (lambda j: np.r_[j, (j[-1] + 1) % q["n"]])(np.flatnonzero(q["tag"] == n))
            i, src = run(m), m["p3"][run(m)]
            if n in seams:  # front lengths decide for both, so that both panels get the same points
                src = M["front"]["p3"][run(M["front"])]
                assert np.allclose(src, m["p3"][i], atol=1e-9), n
            L = np.linalg.norm(np.diff(src, axis=0), axis=1)
            d = np.r_[0, np.cumsum(L)]
            w = np.linspace(0, d[-1], max(2, int(round(d[-1] / P["step"])) + 1))[:-1]
            segs.append(np.stack([np.interp(w, d, x) for x in (*m["u"][i].T, *m["p3"][i].T, *m["p"][i].T)], 1))
            tag.extend([n] * len(w))
        b = np.concatenate(segs)
        u, t = pn.mesh_panel(b[:, :2], P["step"])
        out[k] = dict(u=u, t=t, tag=np.array(tag), nb=len(b), b3=b[:, 2:5], bx=b[:, 5:7])

    def lift(k, u, keep3=None, keepx=None):
        i, w = locate(M[k]["u"], M[k]["t"], u)
        p3, x = ((M[k][q][M[k]["t"][i]] * w[..., None]).sum(1) for q in ("p3", "p"))
        return p3, x
    # Sew.
    tf, tb = out["front"]["tag"], out["back"]["tag"]
    nf, nb = len(out["front"]["u"]), len(out["back"]["u"])
    pos = lambda tag, n: np.flatnonzero(tag == n)
    idx = np.full(nb, -1)
    for n in seams:
        idx[pos(tb, n)] = pos(tf, n)
    for n in ("Lcuff", "hem", "Rcuff", "neck"):
        idx[pos(tb, n)[0]] = pos(tf, n)[0]
    # an inner seam point next to an open edge starts the next segment, so every seam end is covered
    new = np.flatnonzero(idx < 0)
    idx[new] = nf + np.arange(len(new))
    n0 = nf + len(new)
    face = np.concatenate([out["front"]["t"], idx[out["back"]["t"]][:, ::-1]])
    rim, cnt = np.unique(np.sort(face[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
    deg = np.bincount(rim[cnt == 1].ravel())
    rep["open_edges"] = {"edges": int((cnt == 1).sum()), "over_used": int((cnt > 2).sum()), "pinched_vertices": int((deg > 2).sum())}
    if (deg > 2).any() or (cnt > 2).any():
        raise SystemExit(f"broken topology: {rep['open_edges']} {json.dumps(rep)}")
    panel = np.r_[np.zeros(len(out["front"]["t"]), int), np.ones(len(out["back"]["t"]), int)]
    U = np.full((2, n0, 2), np.nan)
    U[0, :nf], U[1, idx] = out["front"]["u"], out["back"]["u"]
    # Reference lines for a print on the flat panel: hem level and centre line (middle of the hem and of the neck).
    hem_u, centre_u = [], []
    for k in ("front", "back"):
        g = lambda n: out[k]["u"][:out[k]["nb"]][out[k]["tag"] == n]
        hem_u.append(float(np.median(g("hem")[:, 1])))
        centre_u.append(float((np.ptp(g("hem")[:, 0]) / 2 + g("hem")[:, 0].min() + np.ptp(g("neck")[:, 0]) / 2 + g("neck")[:, 0].min()) / 2))
        rep[f"flat_size_mm_{k}"] = (1000 * np.ptp(out[k]["u"], 0)).round().tolist() + [round(1000 * float(np.ptp(g("hem")[:, 0])))]
    rep["seconds_panels"] = round(time.time() - t0, 2)
    return dict(hem_u=hem_u, centre_u=centre_u, U=U, f=face, panel=panel, M=M, lift=lift, V=V, s=s, c=c, lm=lm, H=H, rep=rep)


def positions(m, d):
    """TRELLIS.2 surface points (metres) and raw picture coordinates of the vertices of a sewn mesh."""
    n = m["U"].shape[1]
    X, C, XZ = np.zeros((n, 3)), np.zeros(n), np.full((2, n, 2), np.nan)
    for i, k in enumerate(("front", "back")):
        has = ~np.isnan(m["U"][i, :, 0])
        p3, x = d["lift"](k, m["U"][i][has])
        X[has] += p3
        C[has] += 1
        XZ[i][has] = x
    return X / C[:, None], XZ


def fine(d):
    n = d["U"].shape[1]
    _, f, par = pn.subdivide(np.zeros((n, 3)), d["f"])
    U = np.stack([d["U"][i][par].mean(1) for i in (0, 1)])
    pan = np.tile(d["panel"], 4)
    for i in (0, 1):
        has = np.zeros(len(par), bool)
        has[np.unique(f[pan == i])] = True
        U[i][~has] = np.nan
    return dict(U=U, f=f, panel=pan, par=par)


def start(X, body, d):
    """Rigid move plus a smooth shift per column: the seam on the shoulder and sleeve follows the top line of the body."""
    s = body.v[body.s]
    cx = (d["c"][d["lm"]["Lhps"], 0] + d["c"][d["lm"]["Rhps"], 0]) / 2 * d["s"] * P["widen"]
    q = X - [cx, 0, 0]
    top = np.concatenate([d["c"][d["lm"][k]][None] for k in ("Lhps", "Rhps")]).mean(0)[1] * d["s"]
    seam = []
    for S in "LR":
        m = d["M"]["front"]
        i = np.flatnonzero(m["tag"] == S + "top")
        seam.append(m["p3"][i] - [cx, 0, 0])
    sm = np.concatenate(seam)
    o = np.argsort(np.abs(sm[:, 0]))
    gx, gz, gy = np.abs(sm[o, 0]), sm[o, 2], sm[o, 1]
    xs = np.linspace(0.0, 0.42, 85)
    line = np.array([np.median(gz[np.abs(gx - max(x, gx[0])) < 0.012]) if (np.abs(gx - max(x, gx[0])) < 0.012).any() else np.nan for x in xs])
    liney = np.array([np.median(gy[np.abs(gx - max(x, gx[0])) < 0.012]) if (np.abs(gx - max(x, gx[0])) < 0.012).any() else np.nan for x in xs])
    ok = ~np.isnan(line)
    line, liney = (np.interp(xs, xs[ok], y[ok]) for y in (line, liney))
    low = s[s[:, 2] < 1.415]
    ridge = np.array([low[(np.abs(np.abs(low[:, 0]) - x) < 0.008)] [np.argmax(low[(np.abs(np.abs(low[:, 0]) - x) < 0.008)][:, 2])][1:] for x in xs])
    want = gaussian_filter1d(ridge[:, 1], 2) + 0.012
    hps = gx[0]
    lift = want - line
    lift = np.where(xs < hps + 0.01, np.interp(hps + 0.01, xs, lift), lift)
    lift = gaussian_filter1d(lift, 3)
    ax = np.abs(q[:, 0])
    base = float(np.interp(hps + 0.01, xs, lift))
    below = np.clip((q[:, 2] - (top - 0.42)) / 0.22, 0, 1)
    below = below * below * (3 - 2 * below)
    out = q.copy()
    out[:, 2] += base + (np.interp(ax, xs, lift) - base) * below
    # depth: the torso around the trunk, the sleeves around the arms
    tors = np.median(q[(np.abs(q[:, 0]) < 0.10) & (q[:, 2] < top - 0.30)][:, 1])
    lo_, hi_ = (np.quantile(q[(np.abs(q[:, 0]) < 0.10) & (q[:, 2] < top - 0.30)][:, 1], z) for z in (0.02, 0.98))
    ysh = gaussian_filter1d(ridge[:, 0] - liney, 3)
    w = np.clip((ax - 0.12) / 0.10, 0, 1) * below
    b = s[(np.abs(s[:, 0]) < 0.10) & (s[:, 2] > 0.80) & (s[:, 2] < 1.25)][:, 1]
    out[:, 1] += (1 - w) * ((b.min() + b.max()) / 2 - (lo_ + hi_) / 2) + w * np.interp(ax, xs, ysh)
    return out, {"torso_depth_m": round(float(hi_ - lo_), 3), "high_shoulder_x_m": round(float(hps), 4), "column_lift_mm_min_max": [round(float(x) * 1000, 1) for x in (np.min(lift[ok] - base), np.max(lift[ok] - base))]}


def offsets(body):
    """Contact offset per body vertex: 4 mm where the shirt rests, an air layer elsewhere."""
    z, dom = body.v[:, 2], np.array(body.names)[body.dom]
    st = lambda q, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((q - a) / (b - a), 0, 1))
    o = 0.004 + 0.0135 * st(z, 1.335, 1.235)
    arm = np.array([("arm" in d or "elbow" in d) for d in dom])
    for S in ("left", "right"):
        a, e = body.J[f"{S}_arm"], body.J[f"{S}_elbow"]
        k = (body.v - a) @ (e - a) / ((e - a) @ (e - a))
        sel = np.array([d.startswith(S) for d in dom]) & arm
        o[sel] = 0.004 + 0.007 * st(k[sel], 0.15, 0.7)
    e = drape.edges(body.t)  # no step between regions
    for _ in range(40):
        s_, c = np.zeros(len(o)), np.zeros(len(o))
        np.add.at(s_, e[:, 0], o[e[:, 1]]), np.add.at(s_, e[:, 1], o[e[:, 0]]), np.add.at(c, e.ravel(), 1)
        o = np.where(c > 0, 0.5 * o + 0.5 * s_ / np.maximum(c, 1), o)
    return o


def seam_fade(X, U, f, lo=0.012, hi=0.05):
    """0 at a seam, 1 from 5 cm on: the silhouette of a height map is a hard fold that the cloth should not remember."""
    from scipy.spatial import cKDTree
    q = ~np.isnan(U[:, :, 0]).any(0)
    t = np.clip((cKDTree(X[q]).query(X)[0] - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ovoxel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sec", type=float, default=1.2)
    ap.add_argument("--bend", type=float, default=1.5e-5)
    ap.add_argument("--stop-after", choices=["panels", "start"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    d = build(a)
    rep, V = d["rep"], d["V"]
    np.savez(f"{a.out}/maps.npz", front=V["front"]["col"].astype(np.float16), back=V["back"]["col"].astype(np.float16))
    X, XZ = positions(d, d)
    np.savez(f"{a.out}/look_panels.npz", v=X.astype(np.float32), f=d["f"])
    body = Body()
    x0, rep["start"] = start(X, body, d)
    print(json.dumps(rep), flush=True)
    col = lambda n: np.r_[np.tile([[0.85] * 3], (n, 1)), np.tile([[0.75, 0.5, 0.4]], (len(body.v), 1))]
    look = lambda n, x, f: np.savez(f"{a.out}/look_{n}.npz", v=np.concatenate([x, body.v]).astype(np.float32), f=np.concatenate([f, body.t + len(x)]), c=col(len(x)))
    look("start", x0, d["f"])
    if a.stop_after:
        return
    off, log = offsets(body), []
    x = drape.settle(x0, d["f"], X, body.v, body.t, off, sec=a.sec, k_bend=a.bend, rest_angle=True, fold_keep=seam_fade(X, d["U"], d["f"]), log=log)
    m = fine(d)
    Xf, XZf = positions(m, d)
    xf = drape.settle(x[m["par"]].mean(1) , m["f"], Xf, body.v, body.t, off, sec=0.4 * a.sec, iterations=20, k_bend=a.bend, rest_angle=True, fold_keep=seam_fade(Xf, m["U"], m["f"]), ramp=0.15, log=log)
    look("shell", xf, m["f"])
    rep["settle"], rep["seconds_total"] = log, round(time.time() - t0, 2)
    rep["triangles"] = {"coarse": len(d["f"]), "dense": len(m["f"])}
    mv = xf - x0[m["par"]].mean(1)
    rep["settle_move_mm_p50_p95"] = (1000 * np.quantile(np.linalg.norm(mv - np.median(mv, 0), axis=1), [0.5, 0.95])).round(1).tolist()
    np.savez(f"{a.out}/shell.npz", x=xf, f=m["f"], panel=m["panel"], U=m["U"], xz=XZf, coarse_f=d["f"], coarse_panel=d["panel"], n_coarse=len(X), hem_u=d["hem_u"], centre_u=d["centre_u"], outline=d["c"], half_width_units=[d["c"][d["lm"][k], 0] for k in ("Lpit", "Rpit")], scale=d["s"])
    with open(f"{a.out}/shell_report.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(log), "\nSHELL_DONE", flush=True)


if __name__ == "__main__":
    main()
