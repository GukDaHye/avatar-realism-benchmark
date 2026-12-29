#!/usr/bin/env python3
"""Method 1: Robust Weight Transfer + inertial spring bones, and the skinned GLB. CPU only (no VRAM).

  rwt_springbone.py --garment c_blazer

1. RWT (vendor/robust-weight-transfer, native backend, called unmodified): match by distance and normal angle, inpaint the
   rest, smooth, limit to 4 influences. Parts (buttons, flaps) take the weights of the cloth below them.
2. Spring bones. Tops: 4 hem chains + 2 cuffs with one bone each; a bone takes at most half of the hem weight and moves twice
   as far, so the RWT shape stays and the bone adds lag. Skirt: 8 chains of 2 bones that carry the cloth below the hip (they
   follow the RWT weights of their zone). three.js reads only 4 influences per vertex, so everything is limited to 4.
   Each tip is a damped mass on a spring towards the skinned hem: x'' = w^2 (target - x) + 2 z w (0.35 v_target - v) + g - R g.
   A guard keeps the hem samples outside the posed skin: cuffs and jacket hems give up lag first, then hems are pushed out.
3. GLB: the Mode 2 web mesh and textures with ease, skin, baked 24-frame clip, spring parameters in extras and in a JSON file.

Writes work/<garment>/{rwt_display,rwt_nospring_display,rwt_web}.npy, rwt_stats.json, rwt_glbs/<track>_<garment>_rwt.glb + _springbones.json
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import p25  # noqa: E402
from build_dynamic_motion import FPS, FRAMES, Motion  # noqa: E402

sys.path.insert(0, os.path.join("vendor", "robust-weight-transfer"))
import weighttransfer as rwt  # noqa: E402

GB = "/home/higgs/garment-bench"
SPRING = {  # w (rad/s), damping ratio, largest lag (m) at the hem, gravity share, largest spring weight
    "wool_blazer": dict(omega=19.0, zeta=0.45, max_lag=0.040, gravity=0.35),
    "tweed_skirt": dict(omega=13.0, zeta=0.40, max_lag=0.070, gravity=0.35),
    "cotton_shirt": dict(omega=14.0, zeta=0.35, max_lag=0.050, gravity=0.45)}
S_MAX = 0.5
SUB = 8
D4 = {"front": 0, "left": 90, "back": 180, "right": 270}
D8 = {"front": 0, "front_left": 45, "left": 90, "back_left": 135, "back": 180, "back_right": 225, "right": 270, "front_right": 315}
MARGIN = 0.003    # guard distance of the hem samples from the skin
MAX_PUSH = {"skirt": 0.20, "top": 0.05}


def transfer(v, f, comp, motion, skirt):
    """RWT on the main cloth. Returns (vertices, 64) weights with at most 4 influences, and match statistics."""
    q = motion.quads[motion.ext[motion.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    used = np.unique(tri)
    back = np.full(len(motion.v0), -1)
    back[used] = np.arange(len(used))
    bv, bf = motion.v0[used], back[tri]
    idx = np.flatnonzero(comp == 0)
    m = np.full(len(v), -1)
    m[idx] = np.arange(len(idx))
    cv, cf = v[idx], m[f[(comp[f] == 0).all(1)]]
    # the skirt hangs free of the legs: a smaller search distance leaves the far cloth to the inpainting
    dist = 0.05 * np.linalg.norm(np.ptp(cv, axis=0))
    ok, W = rwt.find_matches_closest_surface(bv, bf, p25.vertex_normals(bv, bf), cv, p25.vertex_normals(cv, cf), motion.W[used], dist ** 2, 30.0, True)
    W = rwt.inpaint(cv, cf, W, ok, False)
    e, _ = p25.edges(cf)
    W = rwt.smooth_weights(cv, W, ok, e, 10, 0.2, dist)
    W = np.clip(W, 0, None)
    W /= W.sum(1, keepdims=True)
    # loose cloth does not follow the joint below its hem: a skirt has no knees, and a jacket hem takes half of the thigh motion
    n = motion.names
    for s in ("left", "right"):
        lower = [n.index(f"{s}_{x}") for x in ("knee", "foot", "toe_base")]
        W[:, n.index(f"{s}_leg")] += W[:, lower].sum(1)
        W[:, lower] = 0
        if not skirt:
            W[:, n.index("hips")] += 0.5 * W[:, n.index(f"{s}_leg")]
            W[:, n.index(f"{s}_leg")] *= 0.5
    out = np.zeros((len(v), W.shape[1]))
    out[idx] = W
    rest = np.flatnonzero(comp > 0)
    if len(rest):
        out[rest] = p25.Embedding(v[rest], p25.vertex_normals(v, f)[rest], cv, cf).attribute(W)
    return out, dict(matched_pct=round(100 * float(ok.mean()), 2), distance_threshold_m=round(float(dist), 4), angle_threshold_deg=30.0)


def smooth_limit(W, f, comp):
    """The add-on's own smooth reduction to 4 influences: fades groups out around vertices that have too many."""
    e, _ = p25.edges(f)
    mask = rwt.limit_mask(W, e, dilation_repeat=6, limit_num=4)
    w = np.clip((1 - mask) * W, 0, None)
    return w / w.sum(1, keepdims=True)


def limit4(W, k=4):
    top = np.argsort(-W, 1)[:, :k]
    w = np.take_along_axis(W, top, 1)
    w = np.where(w < 0.004, 0, w)
    return top, w / w.sum(1, keepdims=True)


def zones(garment, v, comp, W, motion):
    """Spring chains. nodes: rest points (first one rides on the body, the others are free masses); w: weight per segment and vertex;
    gain: tip travel per unit of cloth travel (1 / largest weight); share: which body weights each node follows."""
    g, Z, k = garment[2:], [], motion.names.index
    main = comp == 0
    step = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    arm = {s: W[:, [i for i, n in enumerate(motion.names) if n.startswith((f"{s}_elbow", f"{s}_hand", f"{s}_arm"))]].sum(1) for s in ("left", "right")}
    torso = np.clip(1 - 1.4 * (arm["left"] + arm["right"]), 0, 1)
    skirt = g == "skirt"
    z1 = v[main & (torso > 0.9), 2].min()
    zs = [0.80, 0.80 - 0.52 * (0.80 - z1), z1] if skirt else [1.02, z1]
    ring = main & (torso > 0.5) & (v[:, 2] < z1 + 0.05)
    c = (v[ring, :2].max(0) + v[ring, :2].min(0)) / 2
    ang = np.degrees(np.arctan2(v[:, 0] - c[0], -(v[:, 1] - c[1]))) % 360  # 0 = front, 90 = subject-left
    for n, u in (D8 if skirt else D4).items():
        d = np.abs((ang - u + 180) % 360 - 180)
        s = np.clip(1 - d / 45, 0, 1) if skirt else np.where(d < 90, np.cos(np.radians(d)) ** 2, 0)  # both add up to one
        nodes, follow = [], []
        for h in zs:
            m = main & (torso > 0.5) & (np.abs(v[:, 2] - h) < (0.03 if h == z1 else 0.012)) & (s > 0.6)
            nodes.append(np.r_[v[m, :2].mean(0), h])
            follow.append(np.where(m, s, 0))
        if skirt:  # body -> upper segment -> lower segment; below the first blend the chain carries the cloth alone
            on, low = step((zs[0] + 0.02 - v[:, 2]) / 0.13), step((zs[1] + 0.05 - v[:, 2]) / 0.10)
            w = [s * on * (1 - low), s * on * low]
        else:
            w = [S_MAX * step((zs[0] - v[:, 2]) / (zs[0] - z1)) * torso * s]
        Z.append(dict(name=f"skirt_hem_{n}" if skirt else f"{n}_hem", parent="hips", nodes=nodes, follow=follow, w=w, gain=1 if skirt else 1 / S_MAX, kind="skirt" if skirt else "top"))
    if not skirt:
        for sd in ("left", "right"):
            E, H = motion.J[k(f"{sd}_elbow")], motion.J[k(f"{sd}_hand")]
            ax = (H - E) / np.linalg.norm(H - E)
            t = (v - E) @ ax
            t1 = np.percentile(t[(arm[sd] > 0.6) & main], 99.5)
            w = 0.7 * S_MAX * step((t - 0.25 * t1) / (0.75 * t1)) * np.clip((arm[sd] - 0.6) / 0.3, 0, 1)
            near = np.exp(-((np.linalg.norm(v - (E + ax * 0.25 * t1), axis=1) / 0.05) ** 2))
            Z.append(dict(name=f"{sd}_cuff", parent=f"{sd}_elbow", nodes=[E + ax * 0.25 * t1, E + ax * t1], follow=[near, w ** 2], w=[w], gain=1 / S_MAX, kind="cuff"))
    return Z


def body_blend(W, w):
    b = (W * w[:, None]).sum(0) / w.sum()
    b[b < 0.03] = 0
    return b / b.sum()


def polar(M):
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def aim(a, b):
    """Smallest rotation that turns direction a into b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c, s = np.cross(a, b), a @ b
    n = np.linalg.norm(c)
    return np.eye(3) if n < 1e-9 else Rotation.from_rotvec(c / n * np.arctan2(n, s)).as_matrix()


def lbs(v, J, w, T):
    M = np.einsum("nk,nkab->nab", w, T[J][:, :, :3])
    return np.einsum("nab,nb->na", M[:, :, :3], v) + M[:, :, 3]


def simulate(Z, v, comp, J4, w4, W, motion, par, bodies):
    """Matrices of all chain segments (frames, segments, 4, 4) relative to rest. Integrated at 8 substeps per frame."""
    seg = [(i, q) for i, z in enumerate(Z) for q in range(len(z["w"]))]
    free = [(i, q) for i, z in enumerate(Z) for q in range(1, len(z["nodes"]))]  # free node q ends segment q - 1
    F = [body_blend(W, Z[i]["follow"][q] + 1e-15) for i, q in free]
    R_ = [body_blend(W, z["follow"][0] + 1e-15) for z in Z]
    rest = np.array([Z[i]["nodes"][q] for i, q in free])
    dt = 1 / (FPS * SUB)
    blend = lambda b, T, x: np.tensordot(b, T[:, :3], 1) @ np.r_[x, 1]
    rot = lambda b, T: polar(np.tensordot(b, T[:, :3, :3], 1))
    x = np.array([blend(b, motion.fk(0.0), r) for b, r in zip(F, rest)])
    u, prev = np.zeros_like(x), x.copy()
    G = np.array([0, 0, -9.81]) * par["gravity"]
    keep = []
    for s in range((FRAMES - 1) * SUB + 1):
        T = motion.fk(s / SUB)
        tgt = np.array([blend(b, T, r) for b, r in zip(F, rest)])
        if s:
            vt = (tgt - prev) / dt
            for n in range(len(free)):
                R = rot(F[n], T)
                acc = par["omega"] ** 2 * (tgt[n] - x[n]) + 2 * par["zeta"] * par["omega"] * (0.35 * vt[n] - u[n]) + G - R @ G
                u[n] += acc * dt
                x[n] += u[n] * dt
                lag = x[n] - tgt[n]
                L = np.linalg.norm(lag)
                lim = par["max_lag"] * (0.5 if free[n][1] < len(Z[free[n][0]]["nodes"]) - 1 else 1.0)
                if L > lim:
                    x[n] = tgt[n] + lag * lim / L
        prev = tgt
        if s % SUB == 0:
            keep.append((T, tgt.copy(), x.copy()))

    def matrices(k, off, share):
        T, tgt, x = keep[k]
        want = tgt + (share[:, None] * (x - tgt) + off) * np.array([Z[i]["gain"] for i, _ in free])[:, None]
        M, n = [], 0
        for i, z in enumerate(Z):
            p, R = blend(R_[i], T, z["nodes"][0]), rot(R_[i], T)
            for q in range(1, len(z["nodes"])):
                d = z["nodes"][q] - z["nodes"][q - 1]
                R = aim(R @ d, want[n] - p) @ R
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = R, p - R @ z["nodes"][q - 1]
                M.append(m)
                p = p + R @ d  # segments keep their length
                n += 1
        return np.stack(M)
    # Guard. 1: cuffs and jacket hems that would enter the skin give up lag. 2: hems are pushed out, least squares over all samples.
    tot = sum(sum(z["w"]) for z in Z)
    pool = np.flatnonzero((comp == 0) & (tot > 0.08 * tot.max()))
    pick = pool[:: max(1, len(pool) // 5000)]
    a_ = np.zeros((len(pick), len(free)))  # travel of a sample per unit of node offset
    for n, (i, q) in enumerate(free):
        nd = Z[i]["nodes"]
        t = lambda j: np.clip((v[pick] - nd[j - 1]) @ (nd[j] - nd[j - 1]) / ((nd[j] - nd[j - 1]) ** 2).sum(), 0, 1.1)
        a_[:, n] = Z[i]["w"][q - 1][pick] * t(q) * Z[i]["gain"]
        if q < len(nd) - 1:
            a_[:, n] += Z[i]["w"][q][pick] * (1 - np.minimum(t(q + 1), 1)) * Z[i]["gain"]
    hang = [n for n, (i, _) in enumerate(free) if Z[i]["kind"] != "cuff"]
    soft = [n for n, (i, _) in enumerate(free) if Z[i]["kind"] != "skirt"]
    cap = MAX_PUSH["skirt" if Z[0]["kind"] == "skirt" else "top"]

    def solve(k, off, share, rounds):
        for _ in range(rounds):
            p = lbs(v[pick], J4[pick], w4[pick], np.concatenate([keep[k][0], matrices(k, off, share)]))
            g, o, *_ = bodies[k].gap(p)
            bad = g < MARGIN
            if not bad.any():
                break
            for n in soft:
                if (a_[bad, n] > 0.1).any():
                    share[n] = max(0.0, share[n] - 0.25)
            A = np.einsum("nh,nd->nhd", a_[bad][:, hang], o[bad]).reshape(bad.sum(), -1)
            off[hang] += np.linalg.solve(A.T @ A + 0.3 * np.eye(A.shape[1]), A.T @ (MARGIN + 0.002 - g[bad])).reshape(-1, 3)
            off *= np.minimum(1, cap / np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
        return off, share
    offs, shares = np.zeros((FRAMES, len(free), 3)), np.ones((FRAMES, len(free)))
    # skirt nodes start outside the leg that lies in their sector, otherwise a leg already past the cloth is pushed to the wrong side
    legs = np.flatnonzero(np.isin(motion.dom, [motion.names.index(f"{q}_{j}") for q in ("left", "right") for j in ("leg", "knee")]) & motion.ext)
    skirt = [n for n in hang if Z[free[n][0]]["kind"] == "skirt"]
    for k in range(FRAMES):
        for level in sorted({free[n][1] for n in skirt}):
            ns = [n for n in skirt if free[n][1] == level]
            c = keep[k][2][ns].mean(0)
            for n in ns:
                x = keep[k][2][n]
                d = (x - c) * [1, 1, 0]
                r = np.linalg.norm(d)
                p = bodies[k].v[legs]
                p = p[np.abs(p[:, 2] - x[2]) < 0.09] - c
                along = p[:, :2] @ d[:2] / r
                p = along[along > np.cos(np.radians(20)) * np.linalg.norm(p[:, :2], axis=1)]
                if len(p):
                    offs[k, n] = d / r * max(0.0, p.max() + 0.010 - r)
        offs[k], shares[k] = solve(k, offs[k], shares[k], 16)
    sm = lambda q: np.concatenate([q[:1], 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:], q[-1:]])
    offs, shares = sm(offs), np.minimum(sm(shares), shares)
    out = []
    for k in range(FRAMES):  # smoothed over time; the second pass corrects only what is left
        offs[k], shares[k] = solve(k, offs[k], shares[k], 8)
        out.append(matrices(k, offs[k], shares[k]))
    return np.stack(out), np.linalg.norm(offs, axis=2)


# --- GLB --------------------------------------------------------------------------------------------------------------
YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # Blender -> glTF


def read_glb(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    return j, b[28 + n:]


def accessor(j, blob, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
    c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
    return np.frombuffer(blob, dt, a["count"] * c, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], c)


class Writer:
    """Copies the material side of a GLB and packs new geometry."""

    def __init__(self, j, blob):
        self.j = {k: j[k] for k in ("extensionsUsed", "materials", "textures", "samplers") if k in j}
        self.j["asset"] = {"version": "2.0", "generator": "garment-conversion-benchmark phase 2.5"}
        self.bin, self.views, self.acc = b"", [], []
        self.j["images"] = []
        for im in j["images"]:
            bv = j["bufferViews"][im["bufferView"]]
            o = bv.get("byteOffset", 0)
            self.j["images"].append({"mimeType": im["mimeType"], "name": im.get("name", ""), "bufferView": self.view(blob[o:o + bv["byteLength"]])})

    def view(self, data, target=None):
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), **({"target": target} if target else {})})
        self.bin += data
        return len(self.views) - 1

    def add(self, a, kind, target=None, bounds=False):
        a = np.ascontiguousarray(a)
        ct = {"float32": 5126, "uint16": 5123, "uint32": 5125, "uint8": 5121}[a.dtype.name]
        d = {"bufferView": self.view(a.tobytes(), target), "componentType": ct, "count": len(a), "type": kind}
        if bounds:
            q = a.reshape(len(a), -1)
            d["min"], d["max"] = q.min(0).tolist(), q.max(0).tolist()
        self.acc.append(d)
        return len(self.acc) - 1

    def save(self, path):
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.j.update(bufferViews=self.views, accessors=self.acc, buffers=[{"byteLength": len(self.bin)}])
        t = json.dumps(self.j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(self.bin)) + struct.pack("<II", len(t), 0x4E4F534A) + t
                    + struct.pack("<II", len(self.bin), 0x004E4942) + self.bin)


def web_source(garment):
    t, g = garment[0], garment[2:]
    d = f"{GB}/worktrees/garment-track-{t}/outputs/track_{t}/mode2/{g}"
    j, blob = read_glb(f"{d}/conversion/{g}_mode2.glb" if t == "c" else f"{d}/{g}.glb")
    p = j["meshes"][0]["primitives"][0]
    at = {k: accessor(j, blob, i) for k, i in p["attributes"].items()}
    f = accessor(j, blob, p["indices"]).reshape(-1, 3).astype(np.int64)
    return j, blob, at, f


def write_glb(path, j, blob, at, f, pos, normals, Jw, ww, Z, motion, T, M, meta):
    w = Writer(j, blob)
    names, par, n64 = motion.names, motion.parents, len(motion.J)
    # nodes: 0..63 body joints, then the joints and the end of every chain, then the mesh
    rest, parent, nm, drive, spring_joints, sg = list(motion.J), list(par), list(names), [], [], 0
    for z in Z:
        for q, x in enumerate(z["nodes"]):
            last = q == len(z["nodes"]) - 1
            parent.append(names.index(z["parent"]) if q == 0 else len(rest) - 1)
            if not last:
                spring_joints.append(len(rest))
            rest.append(x)
            nm.append(f"spring_{z['name']}" + ("_end" if last else f"_{q}" if len(z["nodes"]) > 2 else ""))
            drive.append(sg + min(q, len(z["nodes"]) - 2))
        sg += len(z["nodes"]) - 1
    rest = np.array(rest)
    allT = [np.concatenate([T[k], M[k][drive]]) for k in range(FRAMES)]
    n = len(rest)
    q_out, t_out = np.zeros((FRAMES, n, 4)), np.zeros((FRAMES, n, 3))
    for k in range(FRAMES):
        G = allT[k][:, :3, :3]
        P = np.einsum("nab,nb->na", G, rest) + allT[k][:, :3, 3]
        for i in range(n):
            p = parent[i]
            R = G[i] if p < 0 else G[p].T @ G[i]
            tr = P[i] if p < 0 else G[p].T @ (P[i] - P[p])
            q_out[k, i], t_out[k, i] = Rotation.from_matrix(YUP @ R @ YUP.T).as_quat(), YUP @ tr
    for k in range(1, FRAMES):
        s = np.sign((q_out[k] * q_out[k - 1]).sum(1))
        q_out[k] *= np.where(s == 0, 1, s)[:, None]
    nodes = [{"name": nm[i], "translation": (YUP @ (rest[i] - (rest[parent[i]] if parent[i] >= 0 else 0))).tolist()} for i in range(n)]
    for i, p in enumerate(parent):
        if p >= 0:
            nodes[p].setdefault("children", []).append(i)
    skin_joints = list(range(n64)) + spring_joints
    ib = np.tile(np.eye(4, dtype=np.float32), (len(skin_joints), 1, 1))
    ib[:, 3, :3] = -(rest[skin_joints] @ YUP.T)  # column-major
    A = dict(POSITION=w.add((pos @ YUP.T).astype(np.float32), "VEC3", 34962, True), NORMAL=w.add((normals @ YUP.T).astype(np.float32), "VEC3", 34962),
             TEXCOORD_0=w.add(at["TEXCOORD_0"], "VEC2", 34962), TEXCOORD_1=w.add(at["TEXCOORD_1"], "VEC2", 34962),
             JOINTS_0=w.add(np.where(ww > 0, Jw, 0).astype(np.uint8), "VEC4", 34962), WEIGHTS_0=w.add(ww.astype(np.float32), "VEC4", 34962))
    prim = dict(attributes=A, indices=w.add(f.astype(np.uint16 if len(pos) < 65535 else np.uint32).ravel(), "SCALAR", 34963), material=0)
    time_acc = w.add((np.arange(FRAMES) / FPS).astype(np.float32), "SCALAR", bounds=True)
    ch, sm = [], []
    for i in range(n):
        for path_, val, kind, dflt in (("rotation", q_out[:, i], "VEC4", np.array([0, 0, 0, 1.0])), ("translation", t_out[:, i], "VEC3", np.array(nodes[i]["translation"]))):
            if np.abs(val - dflt).max() > 1e-6:
                sm.append({"input": time_acc, "output": w.add(val.astype(np.float32), kind), "interpolation": "LINEAR"})
                ch.append({"sampler": len(sm) - 1, "target": {"node": i, "path": path_}})
    nodes.append({"name": meta["garment"], "mesh": 0, "skin": 0, "extras": {"springBones": meta["spring_bones"], "source": "Mode 2 web mesh with overfit ease"}})
    w.j.update(scene=0, scenes=[{"nodes": [i for i, p in enumerate(parent) if p < 0] + [n]}], nodes=nodes, meshes=[{"name": meta["garment"], "primitives": [prim]}],
               skins=[{"joints": skin_joints, "inverseBindMatrices": w.add(ib.reshape(-1, 16), "MAT4"), "skeleton": 0}],
               animations=[{"name": "arm_raise_and_walk_24f", "channels": ch, "samplers": sm}])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w.save(path)
    return len(skin_joints), n, len(ch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    a = ap.parse_args()
    d = f"{p25.WORK}/{a.garment}"
    z = np.load(f"{d}/prepared.npz")
    v, f, comp = z["v"], z["f"], z["comp"]
    motion = Motion()
    fab = p25.FABRIC[a.garment[2:]]
    par = SPRING[fab]
    q = motion.quads[motion.ext[motion.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    T = np.stack([motion.fk(float(k)) for k in range(FRAMES)])
    bodies = [p25.Surface(motion.skin(t), tri) for t in T]  # guard colliders
    t0 = time.time()
    W, info = transfer(v, f, comp, motion, a.garment.endswith('skirt'))
    t_rwt = time.time() - t0
    Z = zones(a.garment, v, comp, W, motion)
    t0 = time.time()
    segw = np.stack([x for q in Z for x in q["w"]], 1)
    comb = lambda w: np.concatenate([w * np.clip(1 - segw.sum(1), 0, 1)[:, None], segw], 1)
    allW = comb(W)
    limW = smooth_limit(allW, f, comp)
    J4, w4 = limit4(limW)
    M, guard = simulate(Z, v, comp, J4, w4, W, motion, par, bodies)
    t_spring = time.time() - t0
    D = np.stack([lbs(v, J4, w4, np.concatenate([T[k], M[k]])) for k in range(FRAMES)])
    Jn, wn = limit4(smooth_limit(W, f, comp))
    N = np.stack([lbs(v, Jn, wn, T[k]) for k in range(FRAMES)])
    # web mesh: ease and weights through the display mesh
    j, blob, at, wf = web_source(a.garment)
    wp = at["POSITION"] @ YUP
    wn_ = at["NORMAL"] @ YUP
    emb = p25.Embedding(wp, wn_, z["v0"], f)
    pos = emb(v)
    Jw, ww = limit4(emb.attribute(limW))
    Wb = np.stack([lbs(pos, Jw, ww, np.concatenate([T[k], M[k]])) for k in range(FRAMES)])
    k = motion.names.index
    caps = [dict(bone=b, end=e, radius_m=round(float(np.median(np.linalg.norm(np.cross(motion.v0[motion.dom == k(b)] - motion.J[k(b)],
            (motion.J[k(e)] - motion.J[k(b)]) / np.linalg.norm(motion.J[k(e)] - motion.J[k(b)])), axis=1))), 4))
            for s in ("left", "right") for b, e in ((f"{s}_leg", f"{s}_knee"), (f"{s}_knee", f"{s}_foot"), (f"{s}_elbow", f"{s}_hand"))]
    sb = [dict(name=f"spring_{q['name']}", parent=q["parent"], joints_m=[[round(float(c), 5) for c in YUP @ x] for x in q["nodes"]],
               omega_rad_s=par["omega"], damping_ratio=par["zeta"], max_lag_m=par["max_lag"], gravity_share=par["gravity"], amplification=q["gain"], follows={motion.names[i]: round(float(x), 3) for i, x in enumerate(body_blend(W, q["follow"][-1] + 1e-15)) if x > 0}) for q in Z]
    meta = dict(garment=a.garment, spring_bones=sb, runtime_colliders_capsules=caps, substeps_per_frame=SUB,
                solver="x'' = w^2 (target - x) + 2 z w (0.35 v_target - v) + share (g - R g); bone tip = target + lag * amplification",
                note="The GLB clip is baked with the posed skin as collider. Capsules are for a live solver and were not measured here.")
    out = f"outputs/phase25/rwt_glbs/track_{a.garment}_rwt.glb"
    nb, nnodes, nch = write_glb(out, j, blob, at, wf, pos, wn_, Jw, ww, Z, motion, T, M, meta)
    with open(out.replace("_rwt.glb", "_springbones.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    np.save(f"{d}/rwt_display.npy", D.astype(np.float32))
    np.save(f"{d}/rwt_nospring_display.npy", N.astype(np.float32))
    np.save(f"{d}/rwt_web.npy", Wb.astype(np.float32))
    np.savez(f"{d}/web_mesh.npz", v=pos, f=wf, comp=comp[f[emb.tri, 0]])
    np.savez(f"{d}/rwt_weights.npz", joints=Jn, weights=wn, joints_spring=J4, weights_spring=w4)
    drop = 1 - np.sort(allW, 1)[:, -4:].sum(1)
    st = dict(garment=a.garment, **info, bone_count_skin=nb, joint_nodes=nnodes, body_bones=len(motion.J), spring_bones=nb - len(motion.J), spring_chains=len(Z), animation_channels=nch,
              vertex_count=len(pos), tri_count=len(wf), glb_size_mb=round(os.path.getsize(out) / 1e6, 3), weight_cut_by_4_influences_p99=round(float(np.percentile(drop, 99)), 4),
              rwt_sec=round(t_rwt, 3), spring_bake_sec=round(t_spring, 3), h200_bake_sec=round(time.time() - T0, 3), peak_vram_gb=0.0,
              guard_push_max_mm=round(float(guard.max() * 1000), 2), spring=par)
    with open(f"{d}/rwt_stats.json", "w") as fh:
        json.dump(st, fh, indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
