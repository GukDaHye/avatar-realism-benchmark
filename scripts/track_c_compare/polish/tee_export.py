#!/usr/bin/env python3
"""Settled tee -> textures, 2K occlusion, two-sided shell, plain GLB.   tee_export.py [--name tee]   -> outputs/build/tee_plain.glb, tee_export.json"""
import argparse
import json
import time

import common as co
import numpy as np
import cloth as cl
import drape as dr
import finish as fi
import grid as gr
import jacket_finish as jf
import shell as sh
import tee_drape as td  # noqa: F401  sets the finer grid
import tee_pattern as tp
import weave as wv
from PIL import Image

T, FABRIC, INK_FLOOR, INSIDE = dr.TEE_T, (0.845, 0.842, 0.836), 0.045, 0.87
SHEEN, SHEEN_INK = (0.38, 0.38, 0.375), 0.45
RIMS = {"front": 0, "back": 0, "sleeve_left": -1, "sleeve_right": -1, "rib": -1}


def pattern(b, refine):
    f, k = b.meta["top"]["front"], b.meta["top"]["back"]
    return tp.build(refine, f["hem_width"] / f["chest_width"], k["chest_width"] / f["chest_width"])


def base_colour(b, P, atlas, px=2048):
    """Ink of the photo on clean cotton at 4096, averaged to 2048: letters keep their photo edges, the grain comes from the knit tile, folds from geometry and occlusion."""
    big = 2 * px
    f, uv, far = atlas.lookup(big)
    piece = np.where(far < 14, atlas.piece[f], -1)
    i = np.flatnonzero(piece == list(P["ids"]).index("front"))
    grid = lambda i, n: (np.stack([i % n, i // n], 1) + 0.5) * (fi.TEX / n)
    x = fi.from_px(atlas.L, "front", grid(i, big))
    fr = fi.photo_frame(b.meta["top"]["front"])
    s = fr["height"] / P["size"]["length"]
    im = np.asarray(Image.open(f"{co.GATE1}/cutouts/top_ink_mask_2k.png").convert("RGB")).astype(np.float32) / 255
    ink = np.zeros(big * big, np.float32)
    ink[i] = fi.cubic(im, fr["cx"] + x[:, 0] * s - 0.5, fr["top"] - x[:, 1] * s - 0.5, b.dev)[:, 0].clip(0, 1)
    ink = ink.reshape(px, 2, px, 2).mean((1, 3))
    f, _, far = atlas.lookup(px)
    piece, shade = np.where(far < 14, atlas.piece[f], -1), np.zeros(px * px, np.float32)
    for k, n in enumerate(P["ids"]):
        i = np.flatnonzero(piece == k)
        shade[i] = fi.tee_seams(P, n, fi.from_px(atlas.L, n, grid(i, px)), b.dev)
    shade = shade.reshape(px, px)
    lin = fi.to_linear(np.array(FABRIC)) * (1 - 0.10 * shade[..., None])
    return fi.to_srgb(lin * (1 - ink[..., None]) + INK_FLOOR ** 1.0 * 0.35 * ink[..., None]), ink, shade


def sheet(P, X, N, L, n, inner=False, rows=None):
    """One piece as a grid part. inner: the other side of the cloth, on the given rows only."""
    a, flat, sg = P["ids"][n], P["flat"][n], P["sign"][n] * (-1 if inner else 1)
    rows = np.arange(len(a)) if rows is None else rows
    i = np.arange(a.size).reshape(a.shape)[rows]
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    q = q if sg > 0 else q[:, ::-1]
    x, m = X[a].reshape(-1, 3), N[a].reshape(-1, 3)
    d = np.linalg.norm(x[q[:, 0]] - x[q[:, 2]], axis=1) <= np.linalg.norm(x[q[:, 1]] - x[q[:, 3]], axis=1)
    t = np.where(d[:, None, None], q[:, [[0, 1, 2], [0, 2, 3]]], q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
    return dict(pos=x + (0 if inner else T) * m, nrm=-m if inner else m, uv0=(fi.to_px(L, n, flat) / fi.TEX).reshape(-1, 2), uv1=(flat * [1, -1]).reshape(-1, 2), tri=t, ids=a.ravel())


def rim(P, X, N, L, n):
    r = RIMS[n] % len(P["ids"][n])
    a, b = P["ids"][n][r], P["ids"][n][r + 1 if r == 0 else r - 1]
    o, i, e = X[a] + T * N[a], X[a], X[a] - X[b]
    e -= (e * N[a]).sum(1, keepdims=True) * N[a]
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    k, C = np.arange(len(a) - 1), len(a)
    q = np.stack([k, k + 1, k + C + 1, k + C], 1)
    if (np.cross(o[1:] - o[:-1], i[:-1] - o[:-1]) * e[:-1]).sum() < 0:
        q = q[:, ::-1]
    u0, u1 = fi.to_px(L, n, P["flat"][n][r]) / fi.TEX, P["flat"][n][r] * [1, -1]
    return dict(pos=np.r_[o, i], nrm=np.r_[e, e], uv0=np.r_[u0, u0], uv1=np.r_[u1, u1], tri=np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))


def tuck_behind(parts, outer, dev, keep=0.0004, k=4, rounds=25):
    """Longer inner faces may cut through the outer face in tight folds: move their vertices inwards until every sample lies behind it."""
    import warp as wp
    off = np.cumsum([0] + [len(p["pos"]) for p in outer])
    mesh = wp.Mesh(points=wp.array(np.concatenate([p["pos"] for p in outer]).astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(np.concatenate([p["tri"] + o for p, o in zip(outer, off)]).astype(np.int32).ravel(), dtype=int, device=dev))
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
    W = np.stack([i[i + j <= k], j[i + j <= k], k - i[i + j <= k] - j[i + j <= k]], 1) / k
    worst = []
    for r in range(rounds):
        worst.append(0.0)
        for p in parts:
            s = np.einsum("sk,tkc->tsc", W, p["pos"][p["tri"]]).reshape(-1, 3)
            h, up = jf.height(s, mesh, dev)
            bad = np.flatnonzero((h > -keep) & (h < 0.004))
            if not len(bad):
                continue
            worst[-1] = max(worst[-1], float(h[bad].max()))
            t, c = bad // len(W), bad % len(W)
            push, wt = np.zeros_like(p["pos"]), np.zeros(len(p["pos"]))
            for q in range(3):
                f = W[c, q] * (h[bad] + keep + 5e-5)
                np.add.at(push, p["tri"][t, q], -f[:, None] * up[bad]), np.add.at(wt, p["tri"][t, q], W[c, q])
            p["pos"] = p["pos"] + push / np.maximum(wt, 1e-9)[:, None]
        if worst[-1] == 0.0:
            break
    cut = 0
    for p in parts:                                                                           # cloth folded onto itself under the arm leaves no room: an inner triangle that still shows is dropped
        s = np.einsum("sk,tkc->tsc", W, p["pos"][p["tri"]]).reshape(-1, 3)
        h = jf.height(s, mesh, dev)[0].reshape(-1, len(W))
        ok = ~((h > -keep / 2) & (h < 0.004)).any(1)
        cut += int((~ok).sum())
        p["tri"] = p["tri"][ok]
    return {"rounds": len(worst), "inner_triangles_dropped": cut, "highest_sample_mm_first_last": [round(1000 * worst[0], 3), round(1000 * worst[-1], 3)]}


def fair_underarm(P, X, T, rounds=160):
    """Volume-keeping (Taubin) fairing of the patch under each arm only, where soft jersey had folded onto itself. Weight 0 beyond 20 cm (sleeve) or 13 cm (body)
    of the underarm seam cross: every other fold stays as the solver left it."""
    from scipy.sparse import coo_matrix, diags
    w, g = np.zeros(len(X)), P["grid"]
    for n in ("front", "back", "sleeve_left", "sleeve_right"):
        x, body = P["flat"][n], n in ("front", "back")
        c = x[g["ns"], -1] if body else x[0, -1]
        d = np.hypot(np.abs(x[..., 0]) - abs(c[0]), x[..., 1] - c[1])
        np.maximum.at(w, P["ids"][n].ravel(), (1 - gr.smooth((d - (0.05 if body else 0.11)) / (0.08 if body else 0.09))).ravel())
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(X), len(X))).tocsr()
    A = diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    Y = X.copy()
    for k in range(rounds):
        for lam in (0.55, -0.565):
            Y = Y + (lam * w)[:, None] * (A @ Y - Y)
    m = np.linalg.norm(Y - X, axis=1) * 1000
    return Y, {"rounds": rounds, "vertices_moved_over_0_5_mm_pct": round(100 * float((m > 0.5).mean()), 2), "moved_mm_p95_max": [round(float(v), 2) for v in (np.percentile(m[w > 0.5], 95), m.max())], "weight_zero_pct": round(100 * float((w == 0).mean()), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="tee")
    a = ap.parse_args()
    t0 = time.time()
    b = dr.Bench(co.GATE1)
    P1, P0 = pattern(b, 2), pattern(b, 1)
    F1 = gr.constraints(P1)[3]
    raw = np.load(f"{co.STATES}/{a.name}.npz")["vertices"]
    raw, faired = fair_underarm(P1, raw, F1)
    skin = [(b.body("bottom"), 0.0032, None)]
    X1, log1 = fi.clear(raw, F1, skin, b.dev, k=3, normals=gr.vertex_normals(raw, F1), thick=T)
    N1 = gr.vertex_normals(X1, F1)
    X0, N0 = gr.coarsen(P0, P1, X1), gr.coarsen(P0, P1, N1)                                  # shading normals of the dense cloth on the web grid
    X0, log0 = fi.clear(X0, gr.constraints(P0)[3], skin, b.dev, k=6, normals=N0, thick=T)
    L = fi.tee_layout(P1)
    atlas = fi.Atlas(P1, b.dev, L)
    base, ink, _ = base_colour(b, P1, atlas, 3072)                                             # the script at 3K; occlusion stays 2K
    shade = np.asarray(Image.fromarray(_.astype(np.float32)).resize((2048, 2048), Image.BILINEAR))
    ink = np.asarray(Image.fromarray(ink.astype(np.float32)).resize((2048, 2048), Image.BOX))
    dense = [sheet(P1, X1, N1, L, n) for n in P1["ids"]]
    around = [(p["pos"], p["tri"]) for p in dense]
    ao, cloth = sh.bake_ao(dense, around, b.dev)
    ao = ao * (1 - 0.30 * shade)
    inner = [sheet(P1, X1, N1, L, n, True) for n in P1["ids"]]
    ao_in, _ = sh.bake_ao(inner, around, b.dev, wide=0.16, near=0.02, gain=1.2, floor=0.35)
    outer, rims, back = [], [], []
    for n in P0["ids"]:
        m = "tee_rib" if n == "rib" else "tee_jersey"
        R = len(P0["ids"][n]) - 1
        rows = np.unique(np.r_[0, np.arange(0, R, 2 if n.startswith("sleeve") else 3), P0["grid"]["ns"] if n in ("front", "back") else 0, R])
        outer.append({**sheet(P0, X0, N0, L, n), "material": m}), rims.append({**rim(P0, X0, N0, L, n), "material": m})
        back.append({**sheet(P0, X0, N0, L, n, True, rows), "material": m + "_inside"})
    poke = tuck_behind(back, outer, b.dev)
    L_ = 116 * np.cbrt(fi.to_linear(np.array(FABRIC)) @ [0.2126, 0.7152, 0.0722]) - 16
    inside = fi.to_linear(np.array(FABRIC)) * ((L_ * INSIDE + 16) / (L_ + 16)) ** 3
    sheen = 1 - (1 - SHEEN_INK) * ink
    im = {"tee_base_color": sh.image(base), "tee_ao": sh.image(ao), "tee_ao_inside": sh.image(ao_in), "tee_sheen": sh.image(np.repeat(sheen[..., None], 3, 2))}
    for k in ("jersey", "rib"):
        im.update({f"{k}_{q}": v for q, v in sh.weave(k).items()})
    rep = {"jersey": wv.KNIT["repeat"], "rib": wv.RIB["repeat"]}
    mats = [sh.material(f"tee_{k}", base="tee_base_color", ao="tee_ao", ao_strength=0.88, tile=k, repeat=rep[k], normal_scale=s, sheen=SHEEN, sheen_tex="tee_sheen") for k, s in (("jersey", 1.35), ("rib", 1.0))]
    mats += [sh.material(f"tee_{k}_inside", factor=inside, ao="tee_ao_inside", ao_strength=0.85, tile=k, repeat=rep[k], normal_scale=0.9, sheen=(0.12,) * 3) for k in ("jersey", "rib")]
    out = sh.write(f"{co.OUT}/tee_plain.glb", "track_c_tee", {"tee": outer + rims + back}, mats, im)
    r = dict(state=a.name, underarm_fairing=faired, clearance_sim=log1, clearance_web=log0, inner_face_behind_outer=poke, ao_p1_p5_p50=np.percentile(ao[cloth], [1, 5, 50]).round(3).tolist(), base_max=round(float(base.max()), 4), export_sec=round(time.time() - t0, 1), **out)
    json.dump(r, open(f"{co.OUT}/tee_export.json", "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
