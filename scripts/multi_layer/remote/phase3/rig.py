#!/usr/bin/env python3
"""Arch A: one shared skeleton for every garment slot -> skinned GLBs with live spring bones. CPU only, no VRAM.

  rig.py [--no-guard]      writes work/a_<layer>_{web,dense}.npy, work/a_<layer>.npz, glb/plain_a_<layer>.glb, work/rig.json

1. Weights: rin-23's robust weight transfer (MIT, utils.py unmodified) from the GNM body to every garment on its web grid.
2. Harmonised smoothing: all garments are one graph. Cloth exchanges weights with its own neighbours AND with the cloth right above or
   below it, so that sleeve on sleeve and waistband on tee bend the same way.
3. Spring bones per garment, a point mass each: x'' = w^2 (anchor - x) + 2 z w (c v_anchor - v), lag clamped to a box in the parent's frame.
4. Guard: where a posed garment comes too close to the posed skin or to the garment below in any frame, its REST shape is moved there.
"""
import time

T0 = time.time()
import os  # noqa: E402
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # Warp opens a CUDA context on init even for CPU work
import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase2")]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from scipy.sparse import csc_matrix, csr_matrix, diags  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import finish as fi  # noqa: E402
import geom  # noqa: E402
import glb as gl  # noqa: E402
import grid as gr  # noqa: E402
from motion import FPS, FRAMES, Motion  # noqa: E402

rwt = geom.load_rwt(f"{ly.GB}/vendor/RobustSkinWeightsTransferCode/src")
HZ = 192                                    # solver steps per second, also in the browser
SKIN, HEM_SKIN, CLOTH, RIM = 0.0032, 0.0022, 0.0016, 0.0010   # clearances (m): skin, tucked hem to skin, cloth to cloth, tee to the waistband rim
step = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
KINDS = {"front_hem": dict(omega=10.5, zeta=0.30, carry=0.35), "back_vent": dict(omega=11.0, zeta=0.30, carry=0.35), "lower_leg": dict(omega=15.0, zeta=0.38, carry=0.45),
         "cuff": dict(omega=16.0, zeta=0.32, carry=0.40), "hem": dict(omega=11.5, zeta=0.28, carry=0.35)}
BOX = {"front_hem": ((-.035, .035), (-.050, .030), (-.012, .025)), "back_vent": ((-.030, .030), (-.030, .050), (-.012, .025)), "lower_leg": ((-.018, .018), (-.022, .022), (-.006, .010)),
       "cuff": ((-.012, .012), (-.012, .012), (-.008, .008)), "hem": ((-.030, .030), (-.030, .030), (-.012, .030))}   # m, parent frame axes x y z (Blender)


# --- 1. transfer ------------------------------------------------------------------------------------------------------
def transfer(x, T, m):
    used, inv = np.unique(m.tri, return_inverse=True)
    bv, bf = m.v0[used], inv.reshape(-1, 3).astype(np.int64)
    n, dist = ly.normals(x, T), 0.05 * float(np.linalg.norm(np.ptp(x, axis=0)))
    rwt.igl = geom
    ok, W = rwt.find_matches_closest_surface(bv, bf, ly.normals(bv, bf), x, T, n, m.W[used], dist ** 2, 30.0)
    # rwt.inpaint, same system; solved with scipy because min_quad_with_fixed belongs to libigl
    L, M = 2 * geom.cotmatrix(x, T), geom.massmatrix(x, T, geom.MASSMATRIX_TYPE_VORONOI)
    Q = csc_matrix(-L + L @ diags(1 / M.diagonal()) @ L)
    u, b = np.flatnonzero(~ok), np.flatnonzero(ok)
    W = W.copy()
    W[u] = splu(Q[u][:, u].tocsc()).solve(-(Q[u][:, b] @ W[b]))
    W, touched = rwt.smooth(x, T, W, ok, dist)
    W = np.clip(W, 0, None)
    return W / W.sum(1, keepdims=True), dict(matched_pct=round(100 * float(ok.mean()), 2), smoothed_pct=round(100 * float(np.mean(touched)), 2), distance_threshold_mm=round(dist * 1000, 1), angle_threshold_deg=30.0)


def fold(W, names, layer):
    """Joints that this garment does not cover hand their share to the next one it does cover."""
    k = names.index

    def give(src, dst, share=1.0):
        src = [i for i, n in enumerate(names) if n.startswith(tuple(src))]
        W[:, k(dst)] += share * W[:, src].sum(1)
        W[:, src] *= 1 - share
    give(("head", "left_eye", "right_eye"), "neck")
    for s in ("left", "right"):
        give((f"{s}_hand",), f"{s}_elbow")
        if layer == "top":
            give((f"{s}_elbow",), f"{s}_arm")
        if layer == "bottom":
            give((f"{s}_toe_base",), f"{s}_foot")                                             # the hem rests on the instep: it takes part of the foot's pitch
            give((f"{s}_foot",), f"{s}_knee", 0.45)
        else:
            give((f"{s}_toe_base", f"{s}_foot", f"{s}_knee"), f"{s}_leg")
        if layer == "jacket":
            give((f"{s}_leg",), "hips", 0.05)
    return W


# --- 2. harmonised smoothing ------------------------------------------------------------------------------------------
def harmonise(G, W, J, names, steps=70, share=0.55):
    """G: {name: Layer}. Returns weights smoothed on the union graph, and how far the weights of touching cloth differed before and after."""
    order = list(G)
    off = np.r_[0, np.cumsum([len(G[n].X0) for n in order])]
    X = np.concatenate([G[n].X0 for n in order])
    N = np.concatenate([ly.normals(G[n].X0, G[n].T0) for n in order])
    A = [ly.neighbour_mean(G[n].T0, len(G[n].X0)) for n in order]
    I, K, V = [], [], []
    for i, a in enumerate(order):
        for b in range(len(order)):
            if b == i or {a, order[b]} == {"top", "top_untucked"}:                          # never worn together
                continue
            P, Q = slice(off[i], off[i + 1]), slice(off[b], off[b + 1])
            d, j = cKDTree(X[Q]).query(X[P], k=6, distance_upper_bound=0.045)
            r = np.arange(off[i], off[i + 1])[:, None].repeat(6, 1)
            ok = np.isfinite(d)
            j = np.where(ok, j, 0) + off[b]
            ok &= (N[r] * N[j]).sum(2) > 0.35                                                # the inside of a sleeve does not belong to the chest
            I.append(r[ok]), K.append(j[ok]), V.append(np.exp(-(d[ok] / 0.018) ** 2) + 1e-3)
    I, K, V = np.concatenate(I), np.concatenate(K), np.concatenate(V)
    C = csr_matrix((V, (I, K)), (len(X), len(X)))
    s = np.asarray(C.sum(1)).ravel()
    C = diags(1 / np.maximum(s, 1e-12)) @ C
    c = share * np.minimum(s / 1.0, 1)                                                       # how much of the exchange goes across the layers
    w = np.concatenate([W[n] for n in order])
    diff = lambda w: [round(float(q), 4) for q in np.percentile(np.abs(w - C @ w).sum(1)[s > 0.2] / 2, [50, 95])]
    before = diff(w)
    at = lambda j: J[names.index(j)]
    arm = np.min([np.linalg.norm((X - at(f"{s_}_arm") - [np.sign(at(f"{s_}_arm")[0]) * 0.02, 0, -0.06]) / [0.17, 0.30, 0.19], axis=1) for s_ in ("left", "right")], 0)
    rate = 0.12 + 0.48 * np.clip(1.5 - arm, 0, 1) + 0.25 * step(1 - np.abs(X[:, 2] - 1.02) / 0.10) + 0.25 * step(1 - np.abs(X[:, 2] - 0.80) / 0.12)
    rate = np.minimum(rate, 0.62)
    for n, a, b in zip(order, off[:-1], off[1:]):                                            # collar and neck rib keep the sharp weights of the neck
        for p in ("rib", "stand"):
            if p in G[n].g0:
                rate[a + np.unique(G[n].g0[p])] = 0.10
    own = lambda w: np.concatenate([A[i] @ w[off[i]:off[i + 1]] for i in range(len(order))])
    for _ in range(steps):
        w = w + rate[:, None] * ((1 - c)[:, None] * own(w) + c[:, None] * (C @ w) - w)
    w = np.clip(w, 0, None)
    w /= w.sum(1, keepdims=True)
    return {n: w[off[i]:off[i + 1]] for i, n in enumerate(order)}, dict(iterations=steps, share_across_layers=share, linked_vertices_pct=round(100 * float((s > 0.2).mean()), 1), weight_difference_between_touching_layers_p50_p95={"before": before, "after": diff(w)})


# --- 3. springs -------------------------------------------------------------------------------------------------------
def springs(L):
    """Bones and vertex weights (web grid) of one garment. follow: joints whose motion the mass wants to keep."""
    x, g, B, w = L.X0, L.g0, [], []

    def bone(name, kind, parent, weight, at, follow):
        q = np.zeros(len(x))
        for a, v in weight:
            np.maximum.at(q, a.ravel(), np.broadcast_to(v, a.shape).ravel())
        w.append(q)
        B.append(dict(name=f"spring_{name}", kind=kind, parent=parent, rest=x[np.unique(at)].mean(0), follow=follow))
    if L.layer == "jacket":
        for s in ("left", "right"):
            f, b = g[f"front_{s}"], g[f"back_{s}"]
            low = lambda a, top: step((top - x[a][..., 2]) / (top - x[a[0]][:, 2].min()))
            across = lambda a: np.linspace(0, 1, a.shape[1])[None]                          # front: 0 = open edge; back: 0 = centre back
            bone(f"front_hem_{s}", "front_hem", "hips", [(f, 0.45 * low(f, 1.00) * step(1.25 - 1.25 * across(f)))], f[0, :6], {"hips": 0.45, "spine_2": 0.15, f"{s}_leg": 0.40})
            bone(f"back_vent_{s}", "back_vent", "hips", [(b, 0.45 * low(b, 0.98) * step(1.15 - 1.2 * across(b)))], b[0, :8], {"hips": 0.65, "spine_2": 0.25, f"{s}_leg": 0.10})
    elif L.layer == "bottom":
        for s in ("left", "right"):
            a = [g[f"{q}_{s}"] for q in ("front", "back")]
            z = x[a[0]][..., 2]
            hem = 0 if z[0].mean() < z[-1].mean() else -1
            z1 = x[a[0][hem], 2].mean()
            bone(f"lower_leg_{s}", "lower_leg", f"{s}_knee", [(q, 0.50 * step((0.46 - x[q][..., 2]) / (0.46 - z1))) for q in a], np.concatenate([q[hem] for q in a]), {f"{s}_knee": 1.0})
    else:
        for s in ("left", "right"):
            a = g[f"sleeve_{s}"]
            r = np.linspace(0, 1, a.shape[0])[:, None]
            bone(f"cuff_{s}", "cuff", f"{s}_arm", [(a[1:], 0.55 * step(r[1:] * 1.05 - 0.05))], a[-1], {f"{s}_arm": 1.0})
        if L.name == "top_untucked":
            hem = np.unique(np.r_[g["front"][0], g["back"][0]])
            body = np.unique(np.r_[g["front"].ravel(), g["back"].ravel()])
            c, z1 = (x[hem].max(0) + x[hem].min(0)) / 2, x[hem, 2].min()
            ang = lambda i: np.degrees(np.arctan2(x[i, 0] - c[0], -(x[i, 1] - c[1]) * 1.6)) % 360
            for n, a in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
                off = lambda i: np.abs((ang(i) - a + 180) % 360 - 180)
                q = np.where(off(body) < 90, np.cos(np.radians(off(body))) ** 2, 0) * 0.75 * step((1.06 - x[body, 2]) / (1.06 - z1))
                bone(f"tee_hem_{n}", "hem", "hips", [(body, q)], hem[off(hem) < 25], {"hips": 0.7, "spine_2": 0.3})
    return B, np.stack(w, 1)


def fit_box(b, w, x, n, gap_in, gap_out):
    """Travel in the six axis directions, limited by the free room at this part of the garment: inward to skin or cloth below, outward to the cloth above."""
    q = np.flatnonzero(w > 0.6 * w.max())
    lim = []
    for ax in range(3):
        for sg, top in zip((-1, 1), BOX[b["kind"]][ax]):
            c = sg * n[q, ax] * w[q]
            room = np.r_[np.where(c < -0.15, (gap_in[q] - SKIN + 0.003) / np.maximum(-c, 1e-6), 9), np.where(c > 0.15, (gap_out[q] - CLOTH + 0.001) / np.maximum(c, 1e-6), 9)]
            lim.append(sg * float(min(abs(top), max(np.percentile(room, 5), 0.002))))
    return tuple(zip(lim[::2], lim[1::2]))


def simulate(B, m, frames=FRAMES):
    """World position of every spring joint per frame. The anchors come from the continuous motion."""
    k, dt, sub = m.names.index, 1 / HZ, HZ // FPS
    tf = lambda T, j, p: T[k(j), :3, :3] @ p + T[k(j), :3, 3]
    x, v, prev, out = None, np.zeros((len(B), 3)), None, []
    for s in range((frames - 1) * sub + 1):
        T = m.fk(s / sub)
        A = np.array([sum(q * tf(T, j, b["rest"]) for j, q in b["follow"].items()) for b in B])
        if x is None:
            x, prev = A.copy(), A
        va, prev = (A - prev) / dt, A
        for i, b in enumerate(B):
            p = KINDS[b["kind"]]
            if s:
                v[i] += dt * (p["omega"] ** 2 * (A[i] - x[i]) + 2 * p["zeta"] * p["omega"] * (p["carry"] * va[i] - v[i]))
                x[i] = x[i] + dt * v[i]
            R, home = T[k(b["parent"]), :3, :3], tf(T, b["parent"], b["rest"])
            lo, hi = np.array(b["box"]).T
            d = R.T @ (x[i] - home)
            q = np.clip(d, lo, hi)
            if (q != d).any():
                vl = R.T @ (v[i] - va[i])
                vl[(q != d) & (vl * d > 0)] *= 0.2                                           # a stop, almost without bounce
                x[i], v[i] = home + R @ q, R @ vl + va[i]
        if s % sub == 0:
            out.append(x.copy())
    return np.stack(out)


def limit4(W, A, rounds=10):
    """At most 4 influences (three.js) without hard edges: cut, smooth, repeat."""
    def cut(w):
        t = np.argpartition(-w, 3, 1)[:, :4]
        o = np.zeros_like(w)
        np.put_along_axis(o, t, np.take_along_axis(w, t, 1), 1)
        o[o < 0.003] = 0
        return o / o.sum(1, keepdims=True)
    for _ in range(rounds):
        few = cut(W)
        lost = np.abs(few - W).sum(1)
        W = few + (np.clip(20 * lost, 0, 0.5))[:, None] * (A @ few - few)
    return cut(W)


def lbs(x, W, T):
    M = np.tensordot(W, T[:, :3], 1)
    return np.einsum("vab,vb->va", M[:, :, :3], x) + M[:, :, 3], M[:, :, :3]


# --- 4. guard ---------------------------------------------------------------------------------------------------------
def fork_map(fn, n, workers=24):
    """fn(0..n-1) in forked workers: the arrays are shared by the fork, only results are sent back."""
    global _FN
    _FN = fn
    with mp.get_context("fork").Pool(min(workers, n)) as p:
        return p.map(_call, range(n), chunksize=1)


def _call(k):
    return _FN(k)


def cpu_mesh(v, t):
    return wp.Mesh(points=wp.array(v.astype(np.float32), dtype=wp.vec3, device="cpu"), indices=wp.array(t.ravel().astype(np.int32), dtype=int, device="cpu"), support_winding_number=True)


SAMPLES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3] * 3])


def guard(x, T, W, TT, h, volumes, A, rounds=10, spread=4, points=False):
    """volumes: [(per frame (vertices, triangles) of a closed volume to stay out of, clearance (scalar or per vertex), test the outer face too)].
    Returns the corrected rest shape and the smallest gap to each volume per round (mm, all frames)."""
    x0, low, near = x.copy(), [], {}
    F = np.arange(len(x))[:, None].repeat(3, 1) if points else T                              # fine grid: its vertices alone; web grid: also edge middles and centres
    SAMPLE = np.array([[1.0, 0, 0]]) if points else SAMPLES
    for r in range(rounds):
        def one(k):
            y, R = lbs(x, W, TT[k])
            n = ly.normals(y, T)
            push, wt, least, keep = np.zeros_like(x), np.zeros(len(x)), [], []
            for j, (vol, clear, both) in enumerate(volumes):
                mesh = cpu_mesh(*vol[k])
                c = np.broadcast_to(clear, len(x))
                nr = near.get((k, j))
                if nr is None:
                    g = fi.gaps(y, mesh, "cpu")[0]
                    nr = np.flatnonzero((g[F] < 0.022).any(1))
                keep.append(nr)
                if not len(nr):
                    least.append(1.0)
                    continue
                f = F[nr]
                want = np.einsum("sk,tk->ts", SAMPLE, c[f]).ravel()
                P = np.einsum("sk,tkc->tsc", SAMPLE, y[f]).reshape(-1, 3)
                g, a = fi.gaps(P, mesh, "cpu")
                if both:
                    g2, a2 = fi.gaps(P + h * np.einsum("sk,tkc->tsc", SAMPLE, n[f]).reshape(-1, 3), mesh, "cpu")
                    a, g = np.where((g2 < g)[:, None], a2, a), np.minimum(g, g2)
                least.append(float((g - want).min()))
                bad = np.flatnonzero(g < want)
                t, q = bad // len(SAMPLE), bad % len(SAMPLE)
                for c_ in range(3):
                    vi, amt = f[t, c_], SAMPLE[q, c_] * np.minimum(want[bad] + 2e-4 - g[bad], 0.012)
                    np.add.at(push, vi, amt[:, None] * np.einsum("nba,nb->na", R[vi], a[bad])), np.add.at(wt, vi, SAMPLE[q, c_])
            return keep, push / np.maximum(wt, 1e-9)[:, None], wt > 0, least
        res = fork_map(one, len(TT))
        for k, q in enumerate(res):
            for j, nr in enumerate(q[0]):
                near[(k, j)] = nr
        D, on = np.stack([q[1] for q in res]), np.stack([q[2] for q in res])
        low.append([round(1000 * min(q[3][j] for q in res), 2) for j in range(len(volumes))])
        if min(low[-1]) >= 0:
            break
        size = np.linalg.norm(D, axis=2) * on
        first = size.argmax(0)                                                               # the frame that needs most decides, others add what is left
        d = D[first, np.arange(len(x))]
        x = x + 1.05 * d
        if r < rounds - 3:                                                                   # spread, so that no dent or spike stays
            e = x - x0
            for _ in range(spread if r < rounds // 2 else min(spread, 4)):
                q = A @ e
                e = np.where((np.linalg.norm(q, axis=1) > np.linalg.norm(e, axis=1))[:, None], 0.5 * (e + q), e)
            x = x0 + e
    return x, low


def solids(x, T, W, TT, h):
    """Posed outer face with capped openings, per frame."""
    def one(k):
        y = lbs(x, W, TT[k])[0]
        return gr.solid(y + ly.normals(y, T) * np.reshape(h, (-1, 1)), T)
    return fork_map(one, len(TT))


def shells(x, T, W, TT, h):
    def one(k):
        y = lbs(x, W, TT[k])[0]
        return gr.shell(y, ly.normals(y, T), np.broadcast_to(h, len(y)), T)
    return fork_map(one, len(TT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    clock, t = {}, time.time()

    def lap(n):
        nonlocal t
        clock[n], t = round(time.time() - t, 2), time.time()
    m = Motion()
    G = {n: ly.Layer(n).web() for n in ly.SOURCES}
    ride = {n: {0: ly.Ride(g.X0, g.T0, g.h, g.trim0, g.trim_t0), 1: ly.Ride(g.X1, g.T1, g.h, *g.dense_trims())} for n, g in G.items()}
    lap("load")
    W, info = {}, {}
    for n, r in zip(G, fork_map(lambda i: transfer(list(G.values())[i].X0, list(G.values())[i].T0, m), len(G))):
        W[n], info[n] = fold(r[0], m.names, G[n].layer), r[1]
    lap("rwt")
    W, har = harmonise(G, W, m.J, m.names)
    lap("harmonise")
    # springs, with the room they have between the layers at rest
    used, inv = np.unique(m.tri, return_inverse=True)
    btri = inv.reshape(-1, 3).astype(np.int64)
    trim = np.zeros(len(G["bottom"].X0))
    for p, d in zip(G["bottom"].trim0, cKDTree(G["bottom"].X0 + G["bottom"].h * ly.normals(G["bottom"].X0, G["bottom"].T0)).query(G["bottom"].trim0, k=3)[1]):
        trim[d] = np.maximum(trim[d], np.linalg.norm(p - G["bottom"].X0[d], axis=1).clip(0, 0.0065) - G["bottom"].h)
    H = {n: g.h + (trim if n == "bottom" else 0.0) for n, g in G.items()}
    solid0 = {n: cpu_mesh(*gr.solid(g.X0 + ly.normals(g.X0, g.T0) * np.reshape(H[n], (-1, 1)), g.T0)) for n, g in G.items()}
    skin0 = cpu_mesh(m.v0[used], btri)
    below = {"top": (), "bottom": ("top",), "jacket": ("top", "bottom"), "top_untucked": ("bottom",)}
    B, S = {}, {}
    for n, g in G.items():
        B[n], ws = springs(g)
        x, nn = g.X0, ly.normals(g.X0, g.T0)
        gin = np.min([fi.gaps(x, skin0, "cpu")[0]] + [fi.gaps(x, solid0[k], "cpu")[0] for k in below[n]], 0)
        gout = np.full(len(x), 1.0) if g.layer == "jacket" else np.maximum(cKDTree(G["jacket"].X0).query(x + g.h * nn)[0] * 0.8, 0)
        for i, b in enumerate(B[n]):
            b["box"] = fit_box(b, ws[:, i], x, nn, gin, gout)
        S[n] = np.concatenate([W[n] * np.clip(1 - ws.sum(1), 0, 1)[:, None], ws], 1)
        S[n] = limit4(S[n], ly.neighbour_mean(g.T0, len(x)))
    lap("spring_weights")
    T = np.stack([m.fk(float(k)) for k in range(FRAMES)])
    home, pos, TT = {}, {}, {}
    for n in G:
        ps, rs = [m.names.index(b["parent"]) for b in B[n]], np.array([b["rest"] for b in B[n]])
        pos[n] = simulate(B[n], m)
        Ts = T[:, ps].copy()
        home[n] = np.einsum("fbij,bj->fbi", Ts[:, :, :3, :3], rs) + Ts[:, :, :3, 3]
        Ts[:, :, :3, 3] = pos[n] - np.einsum("fbij,bj->fbi", Ts[:, :, :3, :3], rs)
        TT[n] = np.concatenate([T, Ts], 1)
    lap("springs")
    bodies = [(m.skin(q)[used], btri) for q in T]
    X, D, log, FIT = {}, {}, {}, {}

    def run(level, x, w, Tr, h, A, rounds):
        """Wearing order: tee, trousers, tee off the waistband, untucked tee over the trousers, jacket over everything."""
        c = CLOTH if level == 0 else CLOTH - 0.0002
        k = {n: dict(T=Tr[n], W=w[n], TT=TT[n]) for n in x}
        vol = lambda n: solids(x[n], Tr[n], w[n], TT[n], h[n])
        y = G["top"].raw["pattern_y"]
        y = y if level else y[G["top"].sub]
        soft = np.where(y < -0.425, HEM_SKIN, SKIN)
        go = lambda n, v, tag, **kw: (x.__setitem__(n, (r := guard(x[n], Tr[n], w[n], TT[n], G[n].h, v, A[n], rounds, points=bool(level), **kw))[0]), log.__setitem__(f"{tag}_{'dense' if level else 'web'}", r[1]))
        go("top", [(bodies, soft, True)], "top")
        go("bottom", [(bodies, SKIN, True), (vol("top"), c, False)], "bottom")
        go("top", [(bodies, soft, True), (shells(x["bottom"], Tr["bottom"], w["bottom"], TT["bottom"], h["bottom"]), RIM, True)], "top_off_waistband", spread=2)
        go("top_untucked", [(bodies, SKIN, True), (vol("bottom"), c, False)], "top_untucked")
        go("jacket", [(bodies, SKIN, True), (vol("top"), c, False), (vol("bottom"), c, False)], "jacket", spread=4 if level else 12)
        if not level:                                                                        # the same blazer over the untucked tee: a second rest shape, shipped as an offset
            keep = x["jacket"]
            go("jacket", [(bodies, SKIN, True), (vol("top_untucked"), c, False), (vol("bottom"), c, False)], "jacket_over_untucked", spread=12)
            FIT["jacket"], x["jacket"] = x["jacket"], keep
        return x
    X = {n: g.X0.copy() for n, g in G.items()}
    A0 = {n: ly.neighbour_mean(g.T0, len(g.X0)) for n, g in G.items()}
    if not a.no_guard:
        X = run(0, X, S, {n: g.T0 for n, g in G.items()}, H, A0, 14)
    lap("guard_web")
    if not a.no_dense:
        W1 = {n: limit4(G[n].U @ S[n], ly.neighbour_mean(G[n].T1, len(G[n].X1)), 2) for n in G}
        D = {n: g.X1 + g.U @ (X[n] - g.X0) for n, g in G.items()}
        if not a.no_guard:
            D = run(1, D, W1, {n: g.T1 for n, g in G.items()}, {n: g.h + (g.U @ trim if n == "bottom" else 0.0) for n, g in G.items()}, {n: ly.neighbour_mean(g.T1, len(g.X1)) for n, g in G.items()}, 7)
    lap("guard_dense")
    # everything moves with the shell it is sewn on: the pieces take the rest correction and the weights of the cloth below them
    out = {}
    for n, g in G.items():
        r = ride[n][0]
        tw = limit4(r.blend(S[n]), csr_matrix(np.eye(len(g.trim0))), 1) if len(g.trim0) else np.zeros((0, S[n].shape[1]))
        tr0 = r.at(X[n])
        out[n] = dict(X=X[n], W=S[n], trim=tr0, trim_W=tw)
        if n in FIT:
            out[n].update(fit=FIT[n], fit_trim=r.at(FIT[n]))
        web = np.stack([np.concatenate([lbs(X[n], S[n], q)[0], lbs(tr0, tw, q)[0]]) for q in TT[n]])
        np.save(f"{ly.WORK}/a_{n}_web.npy", web.astype(np.float32))
        if not a.no_dense:
            r = ride[n][1]
            dt = r.at(D[n])
            dw = r.blend(W1[n])
            np.save(f"{ly.WORK}/a_{n}_dense.npy", np.stack([np.concatenate([lbs(D[n], W1[n], q)[0], lbs(dt, dw, q)[0]]) for q in TT[n]]).astype(np.float32))
        np.savez(f"{ly.WORK}/a_{n}.npz", **({} if a.no_dense else dict(W_dense=W1[n], X_dense=D[n])), X=X[n], W=S[n], TT=TT[n], pos=pos[n], home=home[n], trim=tr0, trim_W=tw, names=np.array(m.names + [b["name"] for b in B[n]]))
    lap("trims_and_poses")
    sizes = {n: write(G[n], out[n], B[n], pos[n], T, m) for n in G}
    lap("export")
    moved = {n: np.linalg.norm(X[n] - g.X0, axis=1) * 1000 for n, g in G.items()}
    if FIT:
        moved["jacket_fit_over_untucked"] = np.linalg.norm(FIT["jacket"] - X["jacket"], axis=1) * 1000
    r = dict(device="cpu", weights=info, harmonised_smoothing=har, max_influences=4, spring_parameters=KINDS, box_limit_m=BOX, springs={n: {b["name"]: dict(parent=b["parent"], follow=b["follow"], box_m=b["box"], lag_max_mm=round(1000 * float(np.linalg.norm(pos[n][:, i] - home[n][:, i], axis=1).max()), 1)) for i, b in enumerate(B[n])} for n in G},
             guard=dict(clearance_mm=dict(skin=1000 * SKIN, tucked_hem=1000 * HEM_SKIN, cloth=1000 * CLOTH, rim=1000 * RIM), smallest_margin_per_round_mm=log, rest_shape_moved_mm_p50_p99_max={n: [round(float(q), 2) for q in np.percentile(v, [50, 99, 100])] for n, v in moved.items()}),
             web=sizes, stages_sec=clock, cpu_processes=24, build_sec=round(time.time() - T0, 2), loaded_modules=sorted({q.split(".")[0] for q in sys.modules if not q.startswith("_")}))
    with open(f"{ly.WORK}/rig.json", "w") as f:
        json.dump(r, f, indent=1)
    for e, i in [(e, i) for e in (X["jacket"] - G["jacket"].X0, FIT.get("jacket", X["jacket"]) - X["jacket"]) for i in np.argsort(-np.linalg.norm(e, axis=1))[:32:8]]:
        print("jacket rest moved mm", (1000 * e[i]).round(1).tolist(), "at", G["jacket"].X0[i].round(3).tolist())
    print(json.dumps({k: v for k, v in r.items() if k not in ("loaded_modules", "spring_parameters", "box_limit_m")}))


def write(L, o, B, pos, T, m):
    """Skinned GLB: own copy of the joints it needs, 25-key clip (the last key closes the loop), spring description in the node extras."""
    W, tw, nb = o["W"], o["trim_W"], len(m.names)
    ps = [m.names.index(b["parent"]) for b in B]
    keep = {i for i in range(nb) if W[:, i].max() > 0} | set(ps) | {m.names.index(j) for b in B for j in b["follow"]}
    while True:
        more = {int(m.parents[i]) for i in keep if m.parents[i] >= 0} - keep
        if not more:
            break
        keep |= more
    keep = sorted(keep)
    slot = {j: i for i, j in enumerate(keep)}
    names, par = [m.names[i] for i in keep] + [b["name"] for b in B], [slot.get(int(m.parents[i]), -1) for i in keep] + [slot[p] for p in ps]
    rs = np.array([b["rest"] for b in B])
    loop = lambda q: np.concatenate([q, q[:1]])
    g = L.glb
    g.skeleton(names, par, np.r_[m.J[keep], rs], loop(np.concatenate([T[:, keep, :3, :3], T[:, ps][:, :, :3, :3]], 1)), loop(np.concatenate([np.stack([m.joints(q)[keep] for q in T]), pos], 1)), np.arange(FRAMES + 1) / FPS, "ml_motion_24f")
    cols = keep + list(range(nb, nb + len(B)))
    C = np.concatenate([W, tw])[:, cols]
    assert np.allclose(C.sum(1), 1)
    top = np.argsort(-C, 1)[:, :4]
    ww = np.take_along_axis(C, top, 1)
    allp, N = L.render_vertices(o["X"], o["trim"]), ly.normals(o["X"], L.T0)
    tn = ly.normals(o["trim"], L.trim_t0) if len(o["trim"]) else np.zeros((0, 3))
    off, fit = 0, L.render_vertices(o["fit"], o["fit_trim"]) - allp if "fit" in o else None
    for prim, ref in zip(g.j["meshes"][0]["primitives"], L.refs):
        v, k = ref[:, 0], ref[:, 1]
        nrm = np.zeros((len(v), 3))
        q = k == ly.OUTER
        nrm[q] = N[v[q]]
        q = k == ly.INNER
        nrm[q] = -N[v[q]]
        q = (k == ly.RIM_OUTER) | (k == ly.RIM_INNER)
        e = o["X"][v[q]] - o["X"][ref[q, 2]]
        nrm[q] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        q = k == ly.TRIM
        nrm[q] = tn[v[q] - L.n0]
        g.replace_positions(prim, allp[off:off + len(v)], nrm)
        if fit is not None:                                                                  # offset (m, glTF axes) added while the untucked tee is worn
            prim["attributes"]["_FIT"] = g.add((fit[off:off + len(v)] @ gl.YUP.T).astype(np.float32), "VEC3", 34962)
        off += len(v)
        prim["attributes"]["JOINTS_0"] = g.add(np.where(ww[v] > 0, top[v], 0).astype(np.uint8), "VEC4", 34962)
        prim["attributes"]["WEIGHTS_0"] = g.add((ww[v] / ww[v].sum(1, keepdims=True)).astype(np.float32), "VEC4", 34962)
    Y = gl.YUP
    spec = dict(solver="x'' = w^2 (anchor - x) + 2 z w (carry * v_anchor - v), lag clamped to a box in the parent joint's rest-aligned frame", step_hz=HZ,
                bones=[dict(name=b["name"], parent=b["parent"], rest=(Y @ b["rest"]).round(6).tolist(), follow=b["follow"], **KINDS[b["kind"]],
                            box_min=[b["box"][0][0], b["box"][2][0], -b["box"][1][1]], box_max=[b["box"][0][1], b["box"][2][1], -b["box"][1][0]]) for b in B])
    g.j["nodes"][0].update(name=f"ml_{L.layer}", skin=0, extras={"springBones": spec})
    g.j["asset"]["generator"] = "multi-layer phase 3, arch A"
    g.moving_ao()
    os.makedirs(f"{ly.OUT}/glb", exist_ok=True)
    g.save(f"{ly.OUT}/glb/plain_a_{L.name}.glb")
    return dict(joints=len(keep), spring_bones=len(B), render_vertices=int(off), triangles=int(sum(len(t) for t in L.tris)))


if __name__ == "__main__":
    main()
