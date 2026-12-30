#!/usr/bin/env python3
"""Physics 1: robust weight transfer (rin-23, MIT) + spring bones at hem and cuffs -> skinned GLB. CPU only, no VRAM.

  rwt_spring.py --staged <dir> --out <work dir> --glb <plain skinned glb>

1. RWT on the web grid: closest-point matches (distance + 30 degree normal test), bilaplacian inpainting, smoothing: the author's code.
   Then extra Laplacian smoothing around armpit and drop shoulder, legs and forearms folded into hips and upper arm.
2. Six spring bones: hem front/back/left/right (child of spine_2) and two cuffs (child of the upper arm). Each is a point mass at the
   hem or cuff: x'' = w^2 (anchor - x) + 2 z w (c v_anchor - v). The anchor is a weighted blend of body joints. The lag is clamped
   to a box in the parent's frame. The joint follows the mass, cloth follows by weight. The browser runs the same solver live.
3. Rest-shape guard: where the skinned cloth would come too close to the posed skin in any frame, the rest shape is moved out there.
"""
import time

T0 = time.time()
import os  # noqa: E402
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # Warp opens a 430 MB CUDA context on init even for CPU work
import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix, csc_matrix, diags  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from motion import FPS, FRAMES, Motion, vertex_normals  # noqa: E402
from tee_state import GB, State, fi, pt  # noqa: E402
import web_tee as wt  # noqa: E402
import geom  # noqa: E402

rwt = geom.load_rwt(f"{GB}/worktrees/phase25/vendor/RobustSkinWeightsTransferCode/src")
HZ = 192                       # solver steps per second, also in the browser
SPRING = {"hem": dict(omega=11.5, zeta=0.28, carry=0.35), "cuff": dict(omega=16.0, zeta=0.30, carry=0.35)}
BOX = {"hem": ((-0.070, 0.070), (-0.050, 0.050), (-0.015, 0.045)), "cuff": ((-0.024, 0.024), (-0.024, 0.024), (-0.012, 0.012))}  # m, parent frame axes x y z
SLACK = {"hem": 0.008, "cuff": 0.004}   # m the guard may have to give
Z_TOP, S_HEM, S_CUFF = 1.06, 0.85, 0.60
CLEAR = 0.0030


def laplace_smooth(W, A, rate, steps):
    for _ in range(steps):
        W = W + rate[:, None] * (A @ W - W)
    return W


def neighbour_mean(T, n):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.unique(np.r_[e, e[:, ::-1]], axis=0)
    return diags(1 / np.bincount(e[:, 0], minlength=n)) @ coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()


def transfer(x, T, m, ig=geom):
    used, inv = np.unique(m.tri, return_inverse=True)
    bv, bf = m.v0[used], inv.reshape(-1, 3).astype(np.int64)
    n, dist = vertex_normals(x, T), 0.05 * float(np.linalg.norm(np.ptp(x, axis=0)))
    rwt.igl = ig
    if ig is not geom:  # one-time comparison with libigl: renamed there since 2024
        ig.barycentric_coordinates_tri = geom.barycentric_coordinates_tri
    ok, W = rwt.find_matches_closest_surface(bv, bf, vertex_normals(bv, bf), x, T, n, m.W[used], dist ** 2, 30.0)
    # rwt.inpaint, same system; solved with scipy because min_quad_with_fixed belongs to libigl
    L, M = 2 * ig.cotmatrix(x, T), ig.massmatrix(x, T, ig.MASSMATRIX_TYPE_VORONOI)
    Q = csc_matrix(-L + L @ diags(1 / M.diagonal()) @ L)
    u, b = np.flatnonzero(~ok), np.flatnonzero(ok)
    W = W.copy()
    W[u] = splu(Q[u][:, u].tocsc()).solve(-(Q[u][:, b] @ W[b]))
    W, touched = rwt.smooth(x, T, W, ok, dist)
    W = np.clip(W, 0, None)
    return W / W.sum(1, keepdims=True), dict(matched_pct=round(100 * float(ok.mean()), 2), smoothed_pct=round(100 * float(np.mean(touched)), 2), distance_threshold_mm=round(dist * 1000, 1), angle_threshold_deg=30.0)


def fold(W, names):
    """Loose cloth has no knees and no elbows, and a hem takes a third of the thigh motion."""
    k = names.index
    for s in ("left", "right"):
        low = [i for i, n in enumerate(names) if n.startswith((f"{s}_elbow", f"{s}_hand"))]
        W[:, k(f"{s}_arm")] += W[:, low].sum(1)
        W[:, low] = 0
        leg = [k(f"{s}_{q}") for q in ("knee", "foot", "toe_base")]
        W[:, k(f"{s}_leg")] += W[:, leg].sum(1)
        W[:, leg] = 0
        W[:, k("hips")] += 0.67 * W[:, k(f"{s}_leg")]
        W[:, k(f"{s}_leg")] *= 0.33
    head = [k(q) for q in ("head", "left_eye", "right_eye")]
    W[:, k("neck")] += W[:, head].sum(1)
    W[:, head] = 0
    return W


def springs(P, x, m):
    """Bones and their vertex weights. follow: joints whose motion the mass wants to keep."""
    w, B, z1 = np.zeros((P["n"], 6)), [], x[:, 2].min()
    step = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
    body = np.unique(np.r_[P["ids"]["front"].ravel(), P["ids"]["back"].ravel()])
    hem = np.unique(np.r_[P["ids"]["front"][0], P["ids"]["back"][0]])
    c = (x[hem].max(0) + x[hem].min(0)) / 2
    ang = np.degrees(np.arctan2(x[:, 0] - c[0], -(x[:, 1] - c[1]) * 1.6)) % 360      # 0 = front, 90 = subject-left; the hem is an ellipse
    for i, (n, a) in enumerate((("front", 0), ("left", 90), ("back", 180), ("right", 270))):
        d = np.abs((ang - a + 180) % 360 - 180)
        q = np.where(d < 90, np.cos(np.radians(d)) ** 2, 0)                            # the four shares add up to one
        w[body, i] = (S_HEM * step((Z_TOP - x[:, 2]) / (Z_TOP - z1)) * q)[body]
        s = hem[d[hem] < 25]
        side = {"left": {"left_arm": 0.06}, "right": {"right_arm": 0.06}}.get(n, {"left_arm": 0.03, "right_arm": 0.03})  # a raised arm pulls the shirt
        rest = 1 - sum(side.values())
        B.append(dict(name=f"spring_hem_{n}", kind="hem", parent="spine_2", rest=x[s].mean(0), follow={"spine_2": 0.55 * rest, "spine_1": 0.45 * rest, **side}))
    for i, sd in ((4, "left"), (5, "right")):
        a = P["ids"][f"sleeve_{sd}"]
        r = np.linspace(0, 1, a.shape[0])[:, None].repeat(a.shape[1], 1)
        w[a[1:], i] = S_CUFF * step(r[1:] * 1.05 - 0.05)
        B.append(dict(name=f"spring_cuff_{sd}", kind="cuff", parent=f"{sd}_arm", rest=x[a[-1]].mean(0), follow={f"{sd}_arm": 1.0}))
    return B, w


def fit_box(b, i, ws, x, n, gap):
    """Travel of a spring in the six axis directions, limited by the free space between cloth and skin at its own part of the ring."""
    q = np.flatnonzero(ws[:, i] > 0.7 * ws[:, i].max())
    lim = []
    for ax in range(3):
        for sg, top in zip((-1, 1), BOX[b["kind"]][ax]):
            into = np.clip(-sg * n[q, ax], 0, None) * ws[q, i]
            free = np.where(into > 0.15, (gap[q] - CLEAR + SLACK[b["kind"]]) / np.maximum(into, 1e-6), 9).min()
            lim.append(sg * float(min(abs(top), max(free, 0.004))))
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
            p = SPRING[b["kind"]]
            if s:
                v[i] += dt * (p["omega"] ** 2 * (A[i] - x[i]) + 2 * p["zeta"] * p["omega"] * (p["carry"] * va[i] - v[i]))
                x[i] = x[i] + dt * v[i]
            R, home = T[k(b["parent"]), :3, :3], tf(T, b["parent"], b["rest"])
            lo, hi = np.array(b["box"]).T
            d = R.T @ (x[i] - home)
            q = np.clip(d, lo, hi)
            if (q != d).any():
                vl = R.T @ (v[i] - va[i])
                vl[(q != d) & (vl * d > 0)] *= 0.2                                     # a stop, almost without bounce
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


def fork_map(fn, n, workers=12):
    """fn(0..n-1) in forked workers: the arrays are shared by the fork, only results are sent back."""
    global _FN
    _FN = fn
    with mp.get_context("fork").Pool(min(workers, n)) as p:
        return p.map(_call, range(n), chunksize=1)


def _call(k):
    return _FN(k)


def guard(x, F, W, TT, bodies, A, target, rounds=14):
    """Move the rest shape out where a posed cloth face comes closer to the posed skin than target. Returns shape and what moved."""
    x0, S = x.copy(), np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [2 / 3] * 3]) / np.array([1, 1, 1, 2, 2, 2, 2])[:, None]
    near, low = [None] * len(TT), []
    for r in range(rounds):
        def one(k):
            y, R = lbs(x, W, TT[k])
            n = vertex_normals(y, F)
            bv, bf, bn = bodies[k]
            nr = near[k]
            if nr is None:
                d = np.sqrt(geom.point_mesh_squared_distance(y, bv, bf)[0])
                nr = np.flatnonzero((d[F] < 0.014).any(1))
            f, push, wt_ = F[nr], np.zeros_like(x), np.zeros(len(x))
            p = np.concatenate([np.einsum("sk,tkc->tsc", S, (y + h * n)[f]).reshape(-1, 3) for h in (0, fi.THICK)])
            _, i, c = geom.point_mesh_squared_distance(p, bv, bf)
            d = p - c
            l = np.linalg.norm(d, axis=1)
            vn = bn[bf[i]].mean(1)
            s = np.where((d * vn).sum(1) >= 0, 1, -1)
            g, out = l * s, np.where((l > 2e-4)[:, None], d * s[:, None] / np.maximum(l, 1e-12)[:, None], vn)
            bad = np.flatnonzero(g < target)
            t, q = (bad % (len(f) * len(S))) // len(S), bad % len(S)
            for c_ in range(3):
                vi, a = f[t, c_], S[q, c_] * (target + 2e-4 - g[bad])
                np.add.at(push, vi, a[:, None] * np.einsum("nba,nb->na", R[vi], out[bad])), np.add.at(wt_, vi, S[q, c_])
            return nr, push, wt_, float(g.min())
        res = fork_map(one, len(TT))
        near = [q[0] for q in res]
        push, wt_, worst = sum(q[1] for q in res), sum(q[2] for q in res), min(1.0, *(q[3] for q in res))
        low.append(round(worst * 1000, 2))
        if worst >= target:
            break
        d = push / np.maximum(wt_, 1e-9)[:, None]
        x = x + 1.1 * np.where((wt_ > 0)[:, None], d, 0)
        if r < rounds - 5:                                                             # spread, so that no dent or spike stays
            e = x - x0
            for _ in range(3):
                q = A @ e
                e = np.where((np.linalg.norm(q, axis=1) > np.linalg.norm(e, axis=1))[:, None], 0.5 * (e + q), e)
            x = x0 + e
    return x, low


def upsample(P0, P1, a):
    from scipy.interpolate import RegularGridInterpolator as G
    out, n = np.zeros((P1["n"], a.shape[1])), np.zeros(P1["n"])
    for q, i0 in P0["ids"].items():
        i1 = P1["ids"][q]
        u = [np.linspace(0, 1, s) for s in i0.shape]
        pts = np.stack(np.meshgrid(*[np.linspace(0, 1, s) for s in i1.shape], indexing="ij"), -1)
        np.add.at(out, i1, G(u, a[i0])(pts)), np.add.at(n, i1, 1)
    return out / n[:, None]


def main():
    ap = argparse.ArgumentParser()
    for k in ("staged", "out", "glb"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    clock, t = {}, time.time()

    def lap(n):
        nonlocal t
        clock[n], t = round(time.time() - t, 3), time.time()
    st, m = State(a.staged), Motion()
    P0, x0, F = st.P0, st.X[st.sub], st.T0.astype(np.int64)
    lap("load")
    W, info = transfer(x0, F, m)
    lap("rwt")
    A = neighbour_mean(F, P0["n"])
    W = fold(W, m.names)
    # drop shoulder and armpit: long, soft blend between chest, clavicle and arm, so that a raised arm does not make a web
    J = np.array([m.J[m.names.index(f"{s}_arm")] for s in ("left", "right")])
    arm = np.min([np.linalg.norm((x0 - j - [np.sign(j[0]) * 0.02, 0, -0.06]) / [0.17, 0.30, 0.19], axis=1) for j in J], 0)
    rate = 0.08 + 0.52 * np.clip(1.5 - arm, 0, 1)
    rate[P0["ids"]["rib"]] = 0.05
    W = laplace_smooth(W, A, rate, 60)
    B, ws = springs(P0, x0, m)
    used, inv = np.unique(m.tri, return_inverse=True)
    gap, n0 = np.sqrt(geom.point_mesh_squared_distance(x0, m.v0[used], inv.reshape(-1, 3).astype(np.int64))[0]), vertex_normals(x0, F)
    for i, b in enumerate(B):
        b["box"] = fit_box(b, i, ws, x0, n0, gap)
    W = np.concatenate([W * np.clip(1 - ws.sum(1), 0, 1)[:, None], ws], 1)
    W = limit4(W, A)
    lap("weights")
    pos = simulate(B, m)
    T = np.stack([m.fk(float(k)) for k in range(FRAMES)])
    ps = [m.names.index(b["parent"]) for b in B]
    rs = np.array([b["rest"] for b in B])
    def full(pos):
        Ts = T[:, ps].copy()
        Ts[:, :, :3, 3] = pos - np.einsum("fbij,bj->fbi", Ts[:, :, :3, :3], rs)
        return np.concatenate([T, Ts], 1)
    TT = full(pos)
    home = np.einsum("fbij,bj->fbi", T[:, ps][:, :, :3, :3], rs) + T[:, ps][:, :, :3, 3]
    lap("springs")
    used, inv = np.unique(m.tri, return_inverse=True)
    bf, bodies = inv.reshape(-1, 3).astype(np.int64), []
    for k in range(FRAMES):
        v = m.skin(T[k])[used]
        bodies.append((v, bf, vertex_normals(v, bf)))
    x, low = guard(x0, F, W, TT, bodies, A, CLEAR)
    lap("guard_web")
    np.savez(f"{a.out}/guard_debug.npz", x0=x0, x=x, W=W, TT=TT, F=F, **{f"id_{k}": v for k, v in P0["ids"].items()})
    # dense mesh for measuring and rendering: same weights and same correction on the simulation grid
    F1 = st.T.astype(np.int64)
    W1 = upsample(P0, st.P1, W)
    A1 = neighbour_mean(F1, st.P1["n"])
    W1 = limit4(W1, A1, 2)
    X1, low1 = guard(st.X + upsample(P0, st.P1, x - x0), F1, W1, TT, bodies, A1, CLEAR - 0.0003, 8)
    lap("guard_dense")
    D = np.stack([lbs(X1, W1, q)[0] for q in TT])
    Wb = np.stack([lbs(x, W, q)[0] for q in TT])
    N = np.stack([lbs(X1, W1, q)[0] for q in full(home)])                              # springs held still: plain skinning
    np.save(f"{a.out}/rwt_dense.npy", D.astype(np.float32)), np.save(f"{a.out}/rwt_web.npy", Wb.astype(np.float32)), np.save(f"{a.out}/rwt_nospring_dense.npy", N.astype(np.float32))
    # GLB: the clip holds body joints and baked springs, plus a 25th key (= F00) that closes the loop
    parts = wt.build(P0, fi.layout(st.P1), x, F)
    fi.write_glb(a.glb, parts, wt.images(f"{a.staged}/winner.glb"))
    g = wt.Glb(a.glb)
    keep = sorted({i for i in range(len(m.names)) if W[:, i].max() > 0} | set(ps) | {m.names.index(j) for b in B for j in b["follow"]})
    while True:
        more = {int(m.parents[i]) for i in keep if m.parents[i] >= 0} - set(keep)
        if not more:
            break
        keep = sorted(set(keep) | more)
    slot = {j: i for i, j in enumerate(keep)}
    names = [m.names[i] for i in keep] + [b["name"] for b in B]
    par = [slot.get(int(m.parents[i]), -1) for i in keep] + [slot[p] for p in ps]
    rest = np.r_[m.J[keep], rs]
    loop = lambda q: np.concatenate([q, q[:1]])
    G = np.concatenate([T[:, keep, :3, :3], T[:, ps][:, :, :3, :3]], 1)
    P = np.concatenate([np.stack([m.joints(q)[keep] for q in T]), pos], 1)
    g.skeleton(names, par, rest, loop(G), loop(P), np.arange(FRAMES + 1) / FPS, "tee_motion_24f")
    cols = keep + list(range(len(m.names), len(m.names) + len(B)))
    Wc = W[:, cols]
    assert np.allclose(Wc.sum(1), 1)
    top = np.argsort(-Wc, 1)[:, :4]
    ww = np.take_along_axis(Wc, top, 1)
    for prim, d in zip(g.j["meshes"][0]["primitives"], parts.values()):
        v = d["ref"][:, 0]
        prim["attributes"]["JOINTS_0"] = g.add(np.where(ww[v] > 0, top[v], 0).astype(np.uint8), "VEC4", 34962)
        prim["attributes"]["WEIGHTS_0"] = g.add((ww[v] / ww[v].sum(1, keepdims=True)).astype(np.float32), "VEC4", 34962)
    spec = dict(solver="x'' = w^2 (anchor - x) + 2 z w (carry * v_anchor - v), lag clamped to a box in the parent joint's rest-aligned frame", step_hz=HZ,
                bones=[dict(name=b["name"], parent=b["parent"], rest=(wt.YUP @ b["rest"]).round(6).tolist(), follow={k: round(v, 5) for k, v in b["follow"].items()}, **SPRING[b["kind"]],
                            box_min=[b["box"][0][0], b["box"][2][0], -b["box"][1][1]], box_max=[b["box"][0][1], b["box"][2][1], -b["box"][1][0]]) for b in B])
    g.j["nodes"][0].update(name="overfit_tee", skin=0, extras={"springBones": spec})
    g.j["asset"]["generator"] = "overfit-tee phase 2.5, physics 1"
    g.moving_ao()
    g.save(a.glb)
    lap("export")
    lag = np.linalg.norm(pos - home, axis=2) * 1000
    r = dict(**info, bones_skin=len(names), body_joints=len(keep), spring_bones=len(B), web_vertices=int(sum(len(d["pos"]) for d in parts.values())), web_triangles=int(sum(len(d["tri"]) for d in parts.values())), dense_vertices=len(X1),
             max_influences=int((W > 0).sum(1).max()), spring_lag_max_mm={b["name"]: round(float(l), 1) for b, l in zip(B, lag.max(0))}, spring=SPRING, box_limit_m=BOX, box_m={b["name"]: b["box"] for b in B},
             rest_guard=dict(target_mm=CLEAR * 1000, min_gap_per_round_web_mm=low, min_gap_per_round_dense_mm=low1, moved_vertices=int((np.linalg.norm(x - x0, axis=1) > 1e-4).sum()), moved_max_mm=round(float(np.linalg.norm(x - x0, axis=1).max() * 1000), 2), moved_p99_mm=round(float(np.percentile(np.linalg.norm(x - x0, axis=1), 99) * 1000), 2)),
             **st.strain_report(D), stages_sec=clock, build_and_bake_sec=round(time.time() - T0, 3), device="cpu", loaded_modules=sorted({q.split(".")[0] for q in sys.modules if not q.startswith("_")}))
    with open(f"{a.out}/rwt_stats.json", "w") as f:
        json.dump(r, f, indent=1)
    with open(f"{a.out}/springbones.json", "w") as f:
        json.dump(spec, f, indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "loaded_modules"}))


if __name__ == "__main__":
    main()
