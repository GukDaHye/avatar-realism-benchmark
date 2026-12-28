#!/usr/bin/env python3
"""Stage 3: body skin PBR maps (4K + 2K) that continue the frozen Gate 1 head skin. CPU, .venv-ai.

Head maps are copied unchanged. Body maps reuse the head's synthetic skin statistics, evaluated in 3D so UV seams do
not show, and carry the head's measured values across the join ring. No lighting is painted in.
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from body_model import Body

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
from author_skin_layers import normal_from_height, save_normal  # noqa: E402
from common import (RES, blur, interp, lin_to_lab, noise3, pad, raster, save_gray, save_rgb, smooth_normals,  # noqa: E402
                    smoothstep, srgb_to_lin)

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
FADE_MM = 70.0  # the head's local tone fades into the body tone over this distance


def read(path):
    x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if x.ndim == 3:
        return srgb_to_lin(x[..., ::-1].astype(np.float32) / 255)
    return x.astype(np.float32) / (65535 if x.dtype == np.uint16 else 255)


def sample(img, uv):
    h, w = img.shape[:2]
    return img[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate1", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.1f}s] {s}", flush=True)
    out, out2 = f"{a.dir}/textures", f"{a.dir}/textures_2k"
    for src, dst in ((f"{a.gate1}/textures", out), (f"{a.gate1}/textures_2k", out2)):
        shutil.copytree(src, dst, dirs_exist_ok=True)

    b = Body()
    d = np.load(f"{a.dir}/track_a_params.npz")
    V, J = d["vertices"] * 1000, d["joints"] * 1000
    j = b.j
    Q, UV = b.quads, b.uv
    head = b.groups["head"][Q].all(1)
    body = ~head & b.groups["skin"][Q].all(1)
    q, uv = Q[body], UV[body]
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    tuv = np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]]).astype(np.float64)
    px = np.stack([tuv[..., 0] * RES, (1 - tuv[..., 1]) * RES], -1)
    idx, bary, _ = raster(px, RES, RES)
    cov = idx >= 0
    # texel size in mm along u and v
    e1, e2 = V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]]
    d1, d2 = tuv[:, 1] - tuv[:, 0], tuv[:, 2] - tuv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]
    pu, pv = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
    size = np.clip(np.stack([np.linalg.norm(pu, axis=1), np.linalg.norm(pv, axis=1)], 1) / RES, 0.05, 5)
    mm = np.full((RES, RES, 2), np.median(size), np.float32)
    mm[cov] = size[idx[cov]]
    texel = float(np.median(mm[cov]))
    R = interp(V.astype(np.float32), tris, idx, bary)
    N = interp(smooth_normals(V, Q).astype(np.float32), tris, idx, bary)
    P, Nm = R[cov], N[cov]
    say(f"body atlas: {cov.mean() * 100:.1f}% covered, median texel {texel:.2f} mm")

    # --- what the head skin does at the join ----------------------------------------------------------
    hq = Q[head & b.groups["skin"][Q].all(1)]
    huv = UV[head & b.groups["skin"][Q].all(1)]
    huv = (huv - [0, 0.5]) * 2
    ring = np.intersect1d(hq, q)
    vuv = np.full((len(V), 2), np.nan)
    vuv[hq] = huv
    ruv = vuv[ring]
    head_maps = {k: read(f"{a.gate1}/textures/{n}.png") for k, n in
                 (("albedo", "composite_albedo"), ("rough", "roughness_map"), ("sss", "sss_weight_map"), ("spec", "specular_map"))}
    # Collar skin: head-mesh vertices far below the jaw. It is synthetic in Gate 1, so it is clean reference skin.
    collar = np.unique(hq)
    jaw = V[d["head_map"]][:, 1].max() - 285
    collar = collar[V[collar, 1] < jaw]
    lg = np.log(np.maximum(head_maps["albedo"], 0.003))
    ref_log = np.median(sample(blur(lg, 6), vuv[collar]), 0)
    prev, bands = lg @ LUM, []
    head_mm = 11.0 * 22 / RES                                # Gate 1 micro tile: 11 mm, repeat 22
    for s_mm in (0.55, 1.2, 2.6):
        cur = blur(lg @ LUM, s_mm / head_mm)
        bands.append(float(np.std(sample(prev - cur, vuv[collar]))))
        prev = cur
    near = {k: sample(blur(v if k != "albedo" else lg, 8), ruv) for k, v in head_maps.items()}
    tree = cKDTree(V[ring])
    dist, nb = tree.query(P, k=6, workers=-1)
    wk = 1 / (dist + 3.0) ** 2
    wk /= wk.sum(1, keepdims=True)
    fade = 1 - smoothstep(dist[:, 0], 0, FADE_MM)
    carry = lambda k, base: ((near[k][nb] * (wk[..., None] if near[k].ndim == 2 else wk)).sum(1) - base)
    say(f"join ring {len(ring)} vertices, collar reference sRGB-linear {np.exp(ref_log).round(3)}, bands {np.round(bands, 4)}")

    # --- anatomy masks from joints ---------------------------------------------------------------------
    def blob(c, r):
        return np.exp(-((P - c) ** 2).sum(1) / (2 * r * r)).astype(np.float32)
    warm = np.zeros(len(P), np.float32)
    for s in ("left", "right"):
        el, kn, an = J[j(f"{s}_elbow")], J[j(f"{s}_knee")], J[j(f"{s}_foot")]
        warm = np.maximum(warm, 0.8 * blob(el + [0, 0, -35], 24))
        warm = np.maximum(warm, 0.7 * blob(kn + [0, 5, 45], 32))
        warm = np.maximum(warm, 0.6 * blob(J[j(f"{s}_toe_base")], 45))
        warm = np.maximum(warm, 0.5 * blob(an + [0, -50, -35], 28))
        for f in ("index", "middle", "ring", "pinky"):
            warm = np.maximum(warm, 0.7 * blob(J[j(f"{s}_hand_{f}_1")], 9))
            warm = np.maximum(warm, 0.6 * blob(J[j(f"{s}_hand_{f}_2")], 6))
            warm = np.maximum(warm, 0.8 * blob(J[j(f"{s}_hand_{f}_4")], 9))
        warm = np.maximum(warm, 0.8 * blob(J[j(f"{s}_hand_thumb_4")], 9))
    groove, toe_h, nail, pale = (np.zeros(len(P), np.float32) for _ in range(4))
    dom = b.dom

    def add_nail(along, across, length, width, up):
        r = (np.abs(along / (length / 2)) ** 3 + np.abs(across / (width / 2)) ** 3) ** (1 / 3)
        return (1 - smoothstep(r, 0.86, 1.04)) * smoothstep(up, 0.25, 0.5)
    for s, sg in (("left", 1), ("right", -1)):
        # fingers
        at0, at = (lambda f, i: b.J0[j(f"{s}_hand_{f}_{i}")]), (lambda f, i: J[j(f"{s}_hand_{f}_{i}")])
        chir = np.sign(np.cross(at0("pinky", 1) - at0("index", 1), at0("middle", 2) - b.J0[j(f"{s}_hand")])[2])
        palm = chir * np.cross(at("pinky", 1) - at("index", 1), at("middle", 2) - J[j(f"{s}_hand")])
        palm /= np.linalg.norm(palm)
        hand = np.linalg.norm(P - J[j(f"{s}_hand_middle_1")], axis=1) < 130
        pale[hand] = np.maximum(pale[hand], smoothstep(Nm[hand] @ palm, 0.1, 0.7))
        for f, w_ in (("thumb", 11.0), ("index", 9.0), ("middle", 9.5), ("ring", 9.0), ("pinky", 7.5)):
            ax = at(f, 4) - at(f, 3)
            ax /= np.linalg.norm(ax)
            vs = np.isin(dom, [j(f"{s}_hand_{f}_{i}") for i in (3, 4)])
            tip = (V[vs] @ ax).max()
            back = -palm
            if f == "thumb":  # the thumbnail faces away from the index finger's flexion side
                side = at("thumb", 3) - at("index", 2)
                back = -palm * 0.6 + side / np.linalg.norm(side) * 0.8
            back = back - ax * (back @ ax)
            back /= np.linalg.norm(back)
            c = at(f, 4)
            m = np.linalg.norm(P - c, axis=1) < 26
            X = P[m]
            al, ac = tip - X @ ax - 1.2 - 5.5, (X - c) @ np.cross(ax, back)
            nail[m] = np.maximum(nail[m], add_nail(al, ac, 11.0, w_, Nm[m] @ back))
        # toes: GNM Body has one fused block, so clefts and rounded toes are drawn as height
        an, tb = J[j(f"{s}_foot")], J[j(f"{s}_toe_base")]
        fwd = (tb - an) * [1, 0, 1]
        fwd /= np.linalg.norm(fwd)
        lat = np.array([fwd[2], 0, -fwd[0]]) * sg                   # toward the little toe
        vs = np.isin(dom, [j(f"{s}_foot"), j(f"{s}_toe_base")])
        fu, fw = (V[vs] - an) @ fwd, (V[vs] - an) @ lat
        front = fu > fu.max() - 45
        wl, wh = fw[front].min(), fw[front].max()
        m = (np.linalg.norm(P - tb, axis=1) < 130) & ((P - an) @ fwd > fu.max() - 75)
        u, t = (P[m] - an) @ fwd, ((P[m] - an) @ lat - wl) / (wh - wl)
        gb = np.linspace(-0.02, 1.02, 27)
        edge = np.array([fu[np.abs((fw - wl) / (wh - wl) - g) < 0.06].max(initial=0) for g in gb])
        back_u = np.interp(t, gb, edge) - u                          # distance behind the front outline
        cuts = np.array([0.0, 0.335, 0.515, 0.68, 0.84, 1.0])
        k = np.clip(np.searchsorted(cuts, t) - 1, 0, 4)
        half = (cuts[k + 1] - cuts[k]) / 2
        xt = np.clip((t - cuts[k] - half) / half, -1, 1)
        reach = np.array([34, 27, 25, 23, 20.0])[k]
        on = 1 - smoothstep(back_u, reach - 9, reach + 3)
        top = smoothstep(Nm[m][:, 1], -0.55, 0.0)                   # not on the sole
        toe_h[m] = (5.0 * (np.sqrt(1 - (0.93 * xt) ** 2) - 1) * on * top).astype(np.float32)
        gap = np.minimum(np.abs(t[:, None] - cuts[1:5]), 9).min(1) * (wh - wl)
        groove[m] = np.maximum(groove[m], np.exp(-(gap / 1.3) ** 2) * on * top)
        wid = 2 * half * (wh - wl)
        nail[m] = np.maximum(nail[m], add_nail(back_u - np.where(k == 0, 9.5, 7.0), xt * half * (wh - wl),
                                               np.where(k == 0, 12.0, 7.5), 0.66 * wid, Nm[m][:, 1] + 0.1))
        pale[m] = np.maximum(pale[m], smoothstep(-Nm[m][:, 1], 0.5, 0.9))
        sole = (P[:, 1] < 12) & (np.sign(P[:, 0]) == sg)
        pale[sole] = np.maximum(pale[sole], smoothstep(-Nm[sole][:, 1], 0.5, 0.9))
    rim = 4 * nail * (1 - nail)                                     # thin darker nail fold
    say("anatomy masks")

    # --- albedo ------------------------------------------------------------------------------------------
    v = sum(k * noise3(P, s, 211 + i) for i, (k, s) in enumerate(zip(np.array(bands) * (0.85, 1.0, 1.0), (0.8, 1.7, 3.2))))
    v += 0.006 * noise3(P, 11, 221) + 0.010 * noise3(P, 34, 222) + 0.010 * noise3(P, 95, 223)
    red = 0.005 * noise3(P, 7, 224) + 0.008 * noise3(P, 22, 225) + 0.006 * noise3(P, 70, 226)
    log = ref_log + carry("albedo", ref_log) * fade[:, None]
    log = log + v[:, None] + red[:, None] * np.array([0.6, -0.6, -0.5])
    log = log + warm[:, None] * np.array([0.0, -0.085, -0.085]) + pale[:, None] * np.array([0.05, 0.03, 0.02])
    log = log + nail[:, None] * np.array([0.13, 0.06, 0.12]) - rim[:, None] * np.array([0.22, 0.34, 0.34]) - groove[:, None] * np.array([0.45, 0.75, 0.80])

    def fill(x):
        im = np.zeros(cov.shape + x.shape[1:], np.float32)
        im[cov] = x
        return pad(im, cov)
    alb = fill(np.exp(log).astype(np.float32))
    # --- roughness, SSS, specular -------------------------------------------------------------------------
    mott = np.clip(0.6 * noise3(P, 1.6, 251) + 0.4 * noise3(P, 4.5, 252), -2.2, 2.2)
    rough = np.clip(0.538 + carry("rough", 0.538) * fade + 0.008 * mott - 0.10 * nail, 0.42, 0.562)
    sss = np.clip(0.315 + carry("sss", 0.315) * fade + 0.03 * warm + 0.004 * mott, 0.28, 0.35)
    spec = np.clip(0.463 + carry("spec", 0.463) * fade + 0.005 * mott, 0.43, 0.50)
    # --- macro normal ----------------------------------------------------------------------------------------
    h = 0.014 * noise3(P, 0.9, 231) + 0.014 * noise3(P, 1.8, 232) + 0.010 * noise3(P, 4.0, 233)
    h = h * (1 - nail) + 0.35 * nail + toe_h - 0.8 * groove
    n = normal_from_height(fill(h.astype(np.float32)), blur(pad(mm, cov), 4))
    n[~cov & (blur(cov.astype(np.float32), 3) < 0.01)] = (0, 0, 1)
    # Neutral at the join so both sides start from the same surface normal.
    near_ring = np.ones((RES, RES), np.float32)
    near_ring[cov] = 0.4 + 0.6 * smoothstep(dist[:, 0], 0, 12)
    n[..., :2] *= near_ring[..., None]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    weight = fill((1 - 0.85 * nail).astype(np.float32))

    half = lambda x: cv2.resize(x.astype(np.float32), (2048, 2048), interpolation=cv2.INTER_AREA)
    save_rgb(f"{out}/body_albedo.png", alb)
    save_rgb(f"{out2}/body_albedo.png", half(alb))
    save_normal(f"{out}/body_normal.png", n)
    save_normal(f"{out2}/body_normal.png", half(n))
    for name, x in (("body_roughness", fill(rough.astype(np.float32))), ("body_sss_weight", fill(sss.astype(np.float32))),
                    ("body_specular", fill(spec.astype(np.float32))), ("body_micro_weight", weight)):
        save_gray(f"{out}/{name}.png", x, 16)
        save_gray(f"{out2}/{name}.png", half(x), 16)
    lab = lambda x: lin_to_lab(np.asarray(x, np.float32).reshape(1, -1, 3))[0]
    close = dist[:, 0] < 8
    rep = {"body_texel_mm_median": round(texel, 3),
           "body_micro_repeat": round(RES * texel / 11.0, 1),
           "atlas_coverage_pct": round(float(cov.mean() * 100), 2),
           "ring_vertices": int(len(ring)),
           "lab_head_at_ring": lab(np.exp(near["albedo"])).mean(0).round(2).tolist(),
           "lab_body_within_8mm": lab(np.exp(log[close])).mean(0).round(2).tolist(),
           "lab_body_mean": lab(np.exp(log)).mean(0).round(2).tolist(),
           "ring_vs_body_8mm": {k: [round(float(near[k].mean()), 4), round(float(x[close].mean()), 4)]
                                for k, x in (("rough", rough), ("sss", sss), ("spec", spec))},
           "runtime_sec": round(time.time() - t0, 1)}
    with open(f"{a.dir}/body_skin_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    say(json.dumps(rep))


if __name__ == "__main__":
    main()
