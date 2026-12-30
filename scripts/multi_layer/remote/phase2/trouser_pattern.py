"""Sewing pattern of the high-waist wide-leg pleated trousers as a welded quad grid. numpy / scipy only.

Five pieces: front and back of each leg (row 0 = waist seam, last row = hem; column 0 = centre seam / inseam, last column = side seam) and one
straight waistband. d = depth below the waist seam, x = distance from the centre front (or back) line, metres.
The two front pleats are real cloth: 34 mm of extra width each, opening within 35 mm below the band and pressed into an outward fold;
the fold of the inner pleat runs on as the pressed crease of the leg, as in the photo.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from grid import add_quads, corners, even_cells, smooth

# Photo: height 1826 px. At 1.000 m the photo's waist is 0.269 m wide; the body measures 0.262 m there, so photo and body share one scale.
SIZE = dict(rim_z=1.047, band=0.042, length=0.953, crotch=0.302, quarter=0.193, band_top_ratio=0.970, pleats=(0.094, 0.1175), pleat_intake=0.034, pleat_open=0.035, pleat_seam=0.020,
            crease_front=0.109, crease_back=0.0975)
GRID = dict(rise=24, leg=58, front=(9, 4, 3, 4, 7), back=(11, 13), band=4)  # web level; the simulation level doubles every count
PIECES = ("front_left", "front_right", "back_left", "back_right", "band")

CURVES = {  # (depth, x) of the outline below the centre seam and along the side seam
    "front_in": [(0.302, -0.047), (0.36, -0.034), (0.45, -0.0245), (0.57, -0.0185), (0.953, -0.0235)],
    "front_side": [(0, 0.221), (0.04, 0.249), (0.10, 0.260), (0.20, 0.263), (0.30, 0.258), (0.40, 0.252), (0.57, 0.2425), (0.953, 0.2435)],
    "back_in": [(0.302, -0.115), (0.36, -0.080), (0.45, -0.056), (0.57, -0.045), (0.953, -0.050)],
    "back_side": [(0, 0.193), (0.05, 0.224), (0.10, 0.250), (0.20, 0.276), (0.30, 0.272), (0.40, 0.262), (0.57, 0.246), (0.953, 0.247)]}
curve = {k: PchipInterpolator(*zip(*v)) for k, v in CURVES.items()}


def inner_edge(side, d, s):
    ext, start, p = (0.047, 0.15, 2.0) if side == "front" else (0.115, 0.13, 2.0)
    u = np.clip((d - start) / (s["crotch"] - start), 0, 1)
    return np.where(d <= s["crotch"], -ext * u ** p, curve[f"{side}_in"](np.maximum(d, s["crotch"])))


def intake(d, s):
    return s["pleat_seam"] + (s["pleat_intake"] - s["pleat_seam"]) * smooth(d / s["pleat_open"])


def panel(side, d, g, s):
    """x of every grid vertex (rows x cols)."""
    d = d[:, None]
    xi = inner_edge(side, d, s)
    lin = lambda a, b, n: a + (b - a) * np.arange(n + 1)[None] / n
    if side == "front":
        w, n = intake(d, s), g["front"]
        a, b = s["pleats"]
        xs = curve["front_side"](d) - 2 * (s["pleat_intake"] - w)
        stops = [xi, 0 * d + a, a + w, b + w, b + 2 * w, xs]
        upper = np.concatenate([lin(p, q, k)[:, (1 if i else 0):] for i, (p, q, k) in enumerate(zip(stops[:-1], stops[1:], n))], 1)
        ci, cr = n[0] + n[1] // 2, 0 * d + s["crease_front"]
        blend = smooth((d - 0.06) / 0.26)
    else:
        xs, ci, cr = curve["back_side"](d), g["back"][0], 0 * d + s["crease_back"]
        upper = lin(xi, xs, sum(g["back"]))
        blend = smooth((d - 0.05) / 0.24)
    C = sum(g[side])
    leg = np.concatenate([lin(xi, cr, ci), lin(cr, xs, C - ci)[:, 1:]], 1)
    return (1 - blend) * upper + blend * leg, ci


def build(refine=1, size=None):
    s = {**SIZE, **(size or {})}
    g = {k: tuple(x * refine for x in v) if isinstance(v, tuple) else v * refine for k, v in GRID.items()}
    t = np.arange(g["rise"] + 1) / g["rise"]
    d = np.r_[s["crotch"] * (1.25 * t - 0.25 * t ** 3), s["crotch"] + (s["length"] - s["crotch"]) * np.arange(1, g["leg"] + 1) / g["leg"]]
    R, rc = len(d), g["rise"]
    ids, x, flat, cells, nid = {}, {}, {}, {}, 0

    def new(shape):
        nonlocal nid
        a = np.arange(nid, nid + int(np.prod(shape))).reshape(shape)
        nid += a.size
        return a
    x["front"], cf = panel("front", d, g, s)
    x["back"], cb = panel("back", d, g, s)
    for k, m in (("front", 1), ("back", -1)):
        for side, sg in (("left", 1), ("right", -1)):
            flat[f"{k}_{side}"] = np.stack([sg * m * x[k], np.repeat(-d[:, None], x[k].shape[1], 1)], 2)  # seen from outside
            c = corners(flat[f"{k}_{side}"])
            cells[f"{k}_{side}"] = even_cells(c, 1 - smooth(((d[:-1] + d[1:]) / 2 - 0.13) / 0.06))
    fl = ids["front_left"] = new((R, x["front"].shape[1]))
    fr = np.empty_like(fl)
    fr[:rc + 1, 0], fr[rc + 1:, 0], fr[:, 1:] = fl[:rc + 1, 0], new(R - rc - 1), new((R, fl.shape[1] - 1))
    ids["front_right"] = fr
    bl, br = np.empty((R, x["back"].shape[1]), int), np.empty((R, x["back"].shape[1]), int)
    bl[:, -1], br[:, -1] = fl[:, -1], fr[:, -1]                                               # side seams
    bl[rc:, 0], br[rc:, 0] = fl[rc:, 0], fr[rc:, 0]                                           # inseams; row rc is the one crotch point
    bl[:rc, 0] = br[:rc, 0] = new(rc)                                                         # centre back
    bl[:, 1:-1], br[:, 1:-1] = new((R, bl.shape[1] - 2)), new((R, br.shape[1] - 2))
    ids["back_left"], ids["back_right"] = bl, br
    # Waistband: centre back -> wearer's right -> centre front (x = 0) -> left -> centre back.
    ring = np.r_[br[0], fr[0, ::-1][1:], fl[0, 1:], bl[0, ::-1][1:]]
    wb, wf = np.diff(x["back"][0]), np.diff(x["front"][0])
    u = np.r_[0, np.cumsum(np.r_[wb, wf[::-1], wf, wb[::-1]])]
    u -= u[-1] / 2
    a = np.empty((g["band"] + 1, len(ring)), int)
    a[0], a[1:, :-1] = ring, new((g["band"], len(ring) - 1))
    a[:, -1] = a[:, 0]
    ids["band"] = a
    v = np.linspace(0, 1, g["band"] + 1)
    flat["band"] = np.stack([np.repeat(u[None], len(v), 0), np.repeat(v[:, None] * s["band"], len(u), 1)], 2)
    c = corners(flat["band"]).copy()
    k = 1 - (1 - s["band_top_ratio"]) * v
    c[:, :, :2, 0] *= k[:-1, None, None]
    c[:, :, 2:, 0] *= k[1:, None, None]
    cells["band"] = even_cells(c)
    sign = {"front_left": -1, "front_right": 1, "back_left": 1, "back_right": -1, "band": 1}
    folds = []
    fade = smooth((0.24 - d) / 0.14)
    nf = g["front"]
    apex = (cf, nf[0] + nf[1] + nf[2] + nf[3] // 2)
    feet = ((nf[0], nf[0] + nf[1]), (nf[0] + nf[1] + nf[2], sum(nf[:4])))
    opened = smooth(d / s["pleat_open"])
    for i in (fl, fr):
        for q in (0, 1):
            ang = opened * 2.0 * fade
            if q == 0:
                ang = np.maximum(ang, opened * 1.1)                                          # goes on as the leg crease
            folds += [(i[r, apex[q]], i[r + 1, apex[q]], ang[r]) for r in range(R - 1) if ang[r] > 0]
            folds += [(i[r, c_], i[r + 1, c_], -0.9 * opened[r] * fade[r]) for c_ in feet[q] for r in range(R - 1) if fade[r] > 0]
    back = 1.1 * smooth((d - 0.22) / 0.16)
    for i in (bl, br):
        folds += [(i[r, cb], i[r + 1, cb], back[r]) for r in range(R - 1) if back[r] > 0]
    P = dict(ids=ids, flat=flat, cells=cells, sign=sign, n=nid, grid=g, size=s, folds=folds, depth=d, x=x, apex=apex, feet=feet, crease=(cf, cb), crotch_row=rc)
    P["mirror"], P["level"] = mirror(P)
    return add_quads(P)


def mirror(P):
    ids, m, w = P["ids"], np.arange(P["n"]), np.zeros(P["n"])
    for k in ("front", "back"):
        m[ids[f"{k}_left"]], m[ids[f"{k}_right"]] = ids[f"{k}_right"], ids[f"{k}_left"]
    a = ids["band"]
    m[a] = a[:, ::-1]
    w[a] = 1
    return m, w


def bend_factors(P, zones):
    k, d = np.ones(P["n"]), P["depth"]
    for n, a in P["ids"].items():
        if n == "band":
            continue
        k[a[d > P["size"]["length"] - 0.036]] = zones["hems"]
        k[a[:, [0, -1]]] = np.maximum(k[a[:, [0, -1]]], 3)
        for c in (P["apex"] if n.startswith("front") else (P["crease"][1],)):
            on = np.ones(len(d), bool) if c == P["crease"][n.startswith("back")] else d < 0.24
            q = a[on][:, c - 1:c + 2]
            k[q] = np.maximum(k[q], zones["front_pleats_and_creases"])
    fly = P["ids"]["front_left"][d < 0.16][:, :P["grid"]["front"][0] // 3]
    k[fly] = np.maximum(k[fly], zones["belt_loops_fly"])
    k[P["ids"]["band"]] = zones["waistband"]
    return k


def initial_shape(P):
    """Round legs below the crotch, one ring around the hips above it, blended over 11 cm."""
    s, d, rc = P["size"], P["depth"], P["crotch_row"]
    X = np.zeros((P["n"], 3))
    z = s["rim_z"] - s["band"] - d
    for side, sg in (("left", 1), ("right", -1)):
        f, b = P["ids"][f"front_{side}"], P["ids"][f"back_{side}"]
        for r in range(len(d)):
            wf, wb = np.diff(P["x"]["front"][r]), np.diff(P["x"]["back"][r])
            arc = np.r_[0, np.cumsum(np.r_[wf, wb[::-1]])]
            g = arc[-1]
            idx = np.r_[f[r], b[r, ::-1][1:]]                                                 # inseam/centre front -> side -> centre back/inseam
            rad = g / (2 * np.pi)
            u = np.clip((d[r] - s["crotch"]) / (s["length"] - s["crotch"]), 0, 1)
            yc = np.interp(d[r], [0.29, 0.57, 0.953], [-0.012, -0.004, 0.012])
            ph = 2 * np.pi * arc / g
            leg = np.stack([rad + 0.003 + 0.022 * u - rad * np.cos(ph), yc - rad * np.sin(ph)], 1)
            t = smooth((s["crotch"] - d[r]) / 0.11)
            q = leg
            if t > 0:
                e = np.interp(d[r], [0, 0.10, 0.20, 0.29], [0.68, 0.68, 0.62, 0.62])          # depth / width of the body
                th = np.linspace(0, np.pi, 721)
                c = np.stack([np.sin(th), -e * np.cos(th)], 1)
                l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
                a = np.interp(arc / g * l[-1], l, th)
                k = g / l[-1]
                cy = np.interp(d[r], [0, 0.06, 0.11, 0.17, 0.21, 0.29], [-0.043, -0.036, -0.024, -0.010, -0.004, -0.010])
                q = (1 - t) * leg + t * np.stack([k * np.sin(a), cy - k * e * np.cos(a)], 1)
                q[[0, -1], 0] = 0
            X[idx] = np.c_[sg * q[:, 0], q[:, 1], np.full(len(idx), z[r])]
        for q in (0, 1):                                                                      # start the pleats outward
            i = f[:, P["apex"][q]]
            c = X[i] - [0, -0.02, 0] - X[i] * [0, 0, 1]
            X[i] += 0.010 * (c / np.linalg.norm(c, axis=1, keepdims=True)) * (smooth(d / 0.035) * smooth((0.24 - d) / 0.14))[:, None]
    a = P["ids"]["band"]
    ring = X[a[0]]
    c = ring.mean(0)
    for r in range(1, a.shape[0]):
        v = r / (a.shape[0] - 1)
        X[a[r]] = c + (ring - c) * (1 - (1 - s["band_top_ratio"]) * v) + [0, 0, v * s["band"]]
    return X
