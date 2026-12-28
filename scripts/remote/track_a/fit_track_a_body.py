#!/usr/bin/env python3
"""Stage 2: fit GNM Body sliders to the photo, set the canonical A-pose, mount the frozen Gate 1 head. CPU, .venv-ai.

Gate 1 head vertices are copied one to one (the head mesh is a sub-mesh of the body mesh); Head and Body
coefficients are not interchangeable. Below the mid neck a biharmonic displacement field joins them to the body.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu
from PIL import Image
from scipy.spatial import cKDTree

from body_model import Body, Slicer, load, shade, sheet

HEIGHT = 1.64            # m; requested range 1.62-1.66 (the photo has no metric scale)
ABDUCTION = 38.0         # deg from vertical, shoulder -> wrist
SHOULDER_SLOPE = 5.0     # deg, relaxed clavicles
LEG_ANGLE = 2.6          # deg from vertical, hip joint -> ankle
SHOE_SOLE = 0.025        # m, trainer sole under the foot
CLOTH = {"waist": 0.024, "hem": 0.016, "chest": 0.028, "leggings": 0.003, "bare": 0.0}  # total width allowance, m
TRUNK = ["hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg"]
Y = np.array([0, 1.0, 0])
# Front-to-back depth is invisible in a frontal photo. Assumed values (m) for a slender adult woman of this height,
# weak weights: (position between shoulder and hip joints, depth, sigma).
DEPTH_PRIOR = ((0.30, 0.205, 0.006), (0.47, 0.178, 0.006), (0.56, 0.175, 0.006), (0.98, 0.212, 0.007))


def head_correspondence(b):
    """Body vertex index of every GNM Head vertex, proven by UV (body = head UV / 2 + (0, 0.5)) and connectivity."""
    h = load("gnm_head")
    g = {str(n): h["vertex_groups"][i] > 0.5 for i, n in enumerate(h["vertex_group_names"])}
    off = b.J0[b.j("left_eye")] - h["template_joint_positions"][2]
    cand = np.flatnonzero(b.groups["head"])
    Vt = load("gnm_body")["template_vertex_positions"]
    hq, bq = h["quads"], b.quads[b.groups["head"][b.quads].all(1)]
    huv = h["quad_uvs"].copy()
    skin = g["skin"][hq].all(1)
    huv[skin] = huv[skin] * 0.5 + [0, 0.5]
    buv = b.uv[b.groups["head"][b.quads].all(1)]
    # Quads match by UV corners + rough position (eyes, teeth and tongue share UV space).
    key = lambda V, q, uv: np.concatenate([uv.mean(1) * 50, V[q].mean(1)], 1)
    d, i = cKDTree(key(Vt, bq, buv)).query(key(h["template_vertex_positions"] + off, hq, huv))
    m = np.full(len(h["template_vertex_positions"]), -1)
    dc = np.abs(huv[:, :, None] - buv[i][:, None]).max(-1)
    c = dc.argmin(2)
    worst = float(np.take_along_axis(dc, c[..., None], 2).max())
    m[hq] = np.take_along_axis(bq[i], c, 1)
    ok = (m >= 0).all() and len(np.unique(m)) == len(m) and set(m) == set(cand)
    same = {tuple(sorted(x)) for x in m[hq]} == {tuple(sorted(x)) for x in bq}
    rep = {"head_vertices": len(m), "bijective_onto_body_head_group": bool(ok), "same_quads": bool(same),
           "max_uv_error": worst}
    if not (ok and same and worst < 2e-3):
        raise SystemExit(f"head/body correspondence failed: {rep}")
    return m, g, h, rep


def photo_measurements(dir_, px_m, kp):
    """Limb and trunk widths (m) read on image rows, left/right averaged, minus a clothing allowance."""
    M = np.load(f"{dir_}/body_masks.npz")
    person, legs, shirt = M["person"], M["leggings"], M["shirt"]
    y = {k: (kp[f"L_{k}"][1] + kp[f"R_{k}"][1]) / 2 for k in ("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle")}

    def runs(m, row):
        r = np.flatnonzero(m[int(round(row))])
        return [len(s) for s in np.split(r, np.flatnonzero(np.diff(r) > 1) + 1) if len(s) > 15] if len(r) else []

    def med(f, row):
        v = [f(row + k) for k in range(-6, 7, 3)]
        v = [x for x in v if x]
        return float(np.median(v)) * px_m if v else None
    lerp = lambda a, c, t: y[a] + (y[c] - y[a]) * t
    pair = lambda m, want: lambda row: (lambda r: (r[0] + r[-1]) / 2 if len(r) == want else None)(runs(m, row))
    out = []
    for t in (0.80, 0.92):
        out.append(("left_arm", "left_elbow", t, med(pair(person, 3), lerp("Shoulder", "Elbow", t)), "bare"))
    for t in (0.10, 0.30, 0.50, 0.70, 0.86):
        out.append(("left_elbow", "left_hand", t, med(pair(person, 3), lerp("Elbow", "Wrist", t)), "bare"))
    for t in (0.44, 0.55, 0.68, 0.80, 0.92):
        out.append(("left_leg", "left_knee", t, med(pair(person, 2), lerp("Hip", "Knee", t)), "leggings"))
    for t in (0.06, 0.20, 0.35, 0.50, 0.65, 0.80):
        out.append(("left_knee", "left_foot", t, med(pair(person, 2), lerp("Knee", "Ankle", t)), "leggings"))
    whole = lambda m: lambda row: int(m[int(round(row))].sum())
    for t, m, c in ((0.36, shirt, "chest"), (0.47, shirt, "waist"), (0.54, shirt, "waist"), (0.63, shirt, "waist"),
                    (0.98, shirt | legs, "hem"), (1.09, legs, "leggings")):
        out.append(("trunk", "", t, med(whole(m), y["Shoulder"] + (y["Hip"] - y["Shoulder"]) * t), c))
    return [(a, c, t, w - CLOTH[k], k) for a, c, t, w, k in out if w], y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--gate1", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    b = Body()
    sl = Slicer(b)
    j = b.j
    hmap, HG, H, corr = head_correspondence(b)
    p = np.load(f"{a.gate1}/gnm_head_params.npz")
    from gate1_mesh import closed_lip_vertices
    G1 = closed_lip_vertices(p["unposed_expression_verts"].astype(np.float64), HG)
    JH = H["template_joint_positions"] + np.tensordot(p["identity"], H["joint_identity_basis"], 1)
    # Both templates share the eye position, but the Head and Body "head"/"neck" joints are defined differently.
    HE = H["template_joint_positions"][2:4].mean(0).astype(float)
    crown = float(G1[:, 1].max())
    chin = float(G1[HG["chin_region"], 1].min())
    head_h = crown - chin
    print(f"Gate 1 head: crown-chin {head_h * 1000:.1f} mm; {corr}")

    with open(f"{a.dir}/body_observations.json") as f:
        kp = json.load(f)["keypoints_xy_score"]
    person = np.load(f"{a.dir}/body_masks.npz")["person"]
    rows = np.flatnonzero(person.any(1))
    # Photo scale from the clothed body below the chin: chin -> floor equals HEIGHT - head height + shoe sole.
    chin_px = 603.0                                   # read off the photo (chin contour), +-4 px
    floor_px = float(rows[-1]) - 0.35 * (rows[-1] - kp["L_Ankle"][1] / 2 - kp["R_Ankle"][1] / 2) * 0.5
    px_m = (HEIGHT - head_h + SHOE_SOLE) / (floor_px - chin_px)
    meas, y = photo_measurements(a.dir, px_m, kp)
    xw = lambda k: abs(kp[f"L_{k}"][0] - kp[f"R_{k}"][0]) * px_m
    seg = lambda u, v: np.mean([np.hypot(*(np.array(kp[f"{s}_{u}"][:2]) - kp[f"{s}_{v}"][:2])) for s in "LR"]) * px_m
    ground = lambda k: (floor_px - y[k]) * px_m - SHOE_SOLE
    joints = {"shoulder_joint_width": xw("Shoulder"), "upper_arm": seg("Shoulder", "Elbow"),
              "forearm": seg("Elbow", "Wrist"), "thigh": seg("Hip", "Knee"), "shin": seg("Knee", "Ankle"),
              "shoulder_height": ground("Shoulder"), "hip_height": ground("Hip"), "knee_height": ground("Knee")}

    # --- MAP fit: skeleton in its correlated PCA space, body_* with unit priors around a female build -------------
    sk, bo = b.idx("skel"), b.idx("body")
    names = [b.names[i] for i in bo]
    A_v = np.concatenate([np.tensordot(b.skel_map, b.VB[sk].astype(float), 1), b.VB[bo].astype(float)])
    A_j = np.concatenate([np.tensordot(b.skel_map, b.JB[sk].astype(float), 1), b.JB[bo].astype(float)])
    A_v, A_j = b.sym(A_v), b.symj(A_j)
    n = len(A_v)
    prior = np.zeros(n)
    # body_001 separates male (-) from female (+), body_000 is overall fullness (checked in the previews).
    prior[len(sk) + names.index("body_000")] = -1.2
    prior[len(sk) + names.index("body_001")] = 2.0
    sig = np.ones(n)
    x = prior.copy()
    X_ = np.array([1.0, 0, 0])

    def rest(x):
        return b.V0 + np.tensordot(x, A_v, 1), b.J0 + np.tensordot(x, A_j, 1)

    def residuals(x):
        """Rows (value - target)/sigma and the Jacobian with the active section edges frozen."""
        V, J = rest(x)
        r, D, log = [], [], []

        def add(name, val, tgt, s, g):
            r.append((val - tgt) / s), D.append(g / s), log.append((name, val, tgt))
        dist = lambda u, v: (np.linalg.norm(J[j(u)] - J[j(v)]), np.einsum("kc,c->k", A_j[:, j(u)] - A_j[:, j(v)],
                             (J[j(u)] - J[j(v)]) / np.linalg.norm(J[j(u)] - J[j(v)])))
        for nm, u, v in (("shoulder_joint_width", "left_arm", "right_arm"), ("upper_arm", "left_arm", "left_elbow"),
                         ("forearm", "left_elbow", "left_hand"), ("thigh", "left_leg", "left_knee"),
                         ("shin", "left_knee", "left_foot")):
            val, g = dist(u, v)
            add(nm, val, joints[nm], 0.006, g)
        eye, eye_g = J[j("left_eye"), 1], A_j[:, j("left_eye"), 1]
        add("chin_above_shoulder_joint", eye - HE[1] + chin - J[j("left_arm"), 1], (y["Shoulder"] - chin_px) * px_m, 0.010,
            eye_g - A_j[:, j("left_arm"), 1])
        sole = np.flatnonzero(b.groups["skin_exterior"] & (b.dom == j("left_foot")))
        lo = sole[V[sole, 1].argmin()]
        # The A-pose legs are closer to vertical than the template's: joint heights use unposed lengths, small error.
        for nm, u in (("shoulder_height", "left_arm"), ("hip_height", "left_leg"), ("knee_height", "left_knee")):
            add(nm, J[j(u), 1] - V[lo, 1], joints[nm], 0.012, A_j[:, j(u), 1] - A_v[:, lo, 1])
        add("stature", eye - HE[1] + crown - V[lo, 1], HEIGHT - 0.0012, 0.0015, eye_g - A_v[:, lo, 1])
        for t, w, s in DEPTH_PRIOR:
            c = J[j("left_arm")] + (J[j("left_leg")] - J[j("left_arm")]) * t
            val, (e1, t1, e2, t2) = sl.width(V, TRUNK, c, Y, np.array([0, 0, 1.0]))
            P = lambda e, k: (A_v[:, e[0]] * (1 - k) + A_v[:, e[1]] * k)[:, 2]
            add(f"assumed depth trunk {t:.2f}", val, w, s, P(e1, t1) - P(e2, t2))
        for u, v, t, w, kind in meas:
            if u == "trunk":
                c = J[j("left_arm")] + (J[j("left_leg")] - J[j("left_arm")]) * t
                val, (e1, t1, e2, t2) = sl.width(V, TRUNK, c, Y, X_)
                ax = X_
            else:
                bone = J[j(v)] - J[j(u)]
                c = J[j(u)] + bone * t
                ax = np.cross(bone / np.linalg.norm(bone), [0, 0, 1.0])
                ax /= np.linalg.norm(ax)
                val, (e1, t1, e2, t2) = sl.width(V, [u, v], c, bone, ax)
            P = lambda e, s: A_v[:, e[0]] * (1 - s) + A_v[:, e[1]] * s
            add(f"width {u}{'>' + v if v else ''} {t:.2f}", val, w, 0.005 if kind in ("bare", "leggings") else 0.009,
                (P(e1, t1) - P(e2, t2)) @ ax)
        return np.array(r), np.array(D), log
    for it in range(14):
        r, D, log = residuals(x)
        step = np.linalg.solve(D.T @ D + np.diag(1 / sig**2), D.T @ r + (x - prior) / sig**2)
        x = x - 0.8 * step
        if it in (0, 13):
            print(f"iter {it}: data {np.sqrt((r**2).mean()):.3f} sigma, |x-prior| {np.linalg.norm(x - prior):.2f}")
    V, J = rest(x)
    r, _, log = residuals(x)
    for nm, val, tgt in log:
        print(f"  {nm:38s} fit {val * 100:7.2f}  photo {tgt * 100:7.2f} cm  diff {(val - tgt) * 1000:+.1f} mm")

    # --- canonical A-pose -------------------------------------------------------------------------
    ang = lambda J, u, v: np.degrees(np.arctan2(abs(J[j(v), 0] - J[j(u), 0]), J[j(u), 1] - J[j(v), 1]))
    arm, leg, pitch, toe = 0.0, 0.0, 0.0, 0.0
    soles = {k: np.flatnonzero(b.groups["skin_exterior"] & (b.dom == j(f"left_{k}"))) for k in ("foot", "toe_base")}
    # Relaxed hand: fingers bend a little toward the palm, more on the little-finger side.
    curl = {}
    for s in ("left", "right"):
        at = lambda f, i: J[j(f"{s}_hand_{f}_{i}")]
        palm = np.cross(at("pinky", 1) - at("index", 1), at("middle", 2) - J[j(f"{s}_hand")])
        palm *= np.sign(palm[2])                      # the template palms face forward (+Z)
        for f, bend in (("index", (7, 12, 6)), ("middle", (10, 15, 8)), ("ring", (13, 18, 9)), ("pinky", (15, 19, 10))):
            axis = np.cross(at(f, 3) - at(f, 2), palm)
            for i, k in zip((2, 3, 4), bend):
                curl[f"{s}_hand_{f}_{i}"] = axis / np.linalg.norm(axis) * np.radians(k)
        axis = np.cross(at("thumb", 3) - at("thumb", 2), at("index", 3) - at("index", 2))
        for i, k in ((1, 11), (2, 8), (3, 6)):
            curl[f"{s}_hand_thumb_{i}"] = axis / np.linalg.norm(axis) * np.radians(k)
    for _ in range(8):
        rot = dict(curl)
        for s, k in (("left", 1), ("right", -1)):
            fa = J[j(f"{s}_toe_base")] - J[j(f"{s}_foot")]
            fa = np.array([fa[2], 0, -fa[0]]) / np.hypot(fa[0], fa[2])   # lateral axis of the foot
            rot[f"{s}_shoulder"] = (0, 0, -k * np.radians(SHOULDER_SLOPE))
            rot[f"{s}_arm"] = (0, 0, -k * np.radians(arm))
            rot[f"{s}_leg"] = (0, 0, -k * np.radians(leg))
            rot[f"{s}_foot"] = np.array([0, 0, k * np.radians(leg)]) + fa * np.radians(pitch)
            rot[f"{s}_toe_base"] = fa * np.radians(toe)
        PV, PJ = b.pose(V, J, rot)
        F = PV[np.concatenate(list(soles.values()))]
        zc = np.quantile(F[:, 2], [0.22, 0.60, 0.80])
        heel, ball, tip = (F[m][F[m, 1].argmin()] for m in (F[:, 2] < zc[0], (F[:, 2] > zc[1]) & (F[:, 2] < zc[2]), F[:, 2] > zc[2]))
        slope = np.degrees(np.arctan2(heel[1] - ball[1], ball[2] - heel[2]))
        arm += ang(PJ, "left_arm", "left_hand") - ABDUCTION
        leg += ang(PJ, "left_leg", "left_foot") - LEG_ANGLE
        pitch -= slope
        toe -= 0.7 * np.degrees(np.arctan2(ball[1] - tip[1], max(tip[2] - ball[2], 0.02)))
    print(f"pose: arm {arm:.2f} leg {leg:.2f} foot {pitch:.2f} toe {toe:.2f} deg; sole heel/ball/toe "
          f"{(np.array([heel[1], ball[1], tip[1]]) - F[:, 1].min()) * 1000} mm")
    lift = F[:, 1].min()
    PV[:, 1] -= lift
    PJ[:, 1] -= lift

    # --- mount the Gate 1 head -------------------------------------------------------------------------
    # Translation (no rotation, no scale) and face sliders that bring the body's own head, neck and collar closest.
    fc = b.idx("face")
    ext = HG["skin_exterior"]
    near = hmap[ext]
    B = b.VB[fc][:, near].astype(float).reshape(len(fc), -1).T
    B = np.concatenate([B, -np.tile(np.eye(3), (len(near), 1))], 1)
    base = PV[near] + np.tensordot(p["expression"], b.EB[:, near].astype(float), 1)
    reg = np.diag(np.r_[np.full(len(fc), 0.003**2), np.zeros(3)])
    sol = np.linalg.solve(B.T @ B + reg, B.T @ (G1[ext] - base).ravel())
    zf, t = sol[:-3], sol[-3:]
    t[0] = -np.median(G1[ext][:, 0] + G1[H["mirror_indices"]][ext][:, 0]) / 2  # cranium on the body midline
    target = G1 + t
    PV2 = PV + np.tensordot(zf, b.VB[fc].astype(float), 1) + np.tensordot(p["expression"], b.EB.astype(float), 1)
    miss = np.linalg.norm(PV2[near] - target[ext], axis=1) * 1000
    # exact zone: everything above a plane through the mid neck (lower at the nape than under the chin)
    s_h = G1[:, 1] - JH[0, 1]
    exact_h = s_h > 0.022 - 0.30 * (G1[:, 2] - JH[0, 2])
    exact_h |= ~HG["skin"] | HG["mouth_sock"] | HG["eye_sockets"]
    nv = len(PV)
    q = b.quads
    e = np.unique(np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    L_ = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv)).tocsr()
    Lap = eye(nv) - diags(1 / np.maximum(np.asarray(L_.sum(1)).ravel(), 1)) @ L_
    fixed = np.zeros(nv, bool)
    disp = np.zeros((nv, 3))
    fixed[hmap[exact_h]] = True
    disp[hmap[exact_h]] = target[exact_h] - PV2[hmap[exact_h]]
    ring = PV2[hmap[~exact_h]]
    d_ring, _ = cKDTree(ring).query(PV2)
    in_head = b.groups["head"]
    fixed |= ~in_head & (d_ring > 0.045)
    free = np.flatnonzero(~fixed)
    LL = (Lap.T @ Lap).tocsc()
    disp[free] = splu(LL[free][:, free].tocsc()).solve(-(LL[free][:, fixed] @ disp[fixed]))
    F_ = PV2 + disp
    F_[hmap[exact_h]] = target[exact_h]
    F_[:, 1] -= F_[:, 1].min()
    err = np.linalg.norm(F_[hmap] - (target + [0, F_[hmap[0], 1] - target[0, 1], 0]), axis=1) * 1000
    print(f"face sliders residual mean {miss.mean():.2f} mm; blended verts {len(free)}, "
          f"Gate 1 positions kept exactly on {int(exact_h.sum())}/{len(exact_h)}; max move below {err.max():.1f} mm")
    J_out = PJ.copy()

    # --- body dimensions ------------------------------------------------------------------------------
    ys = np.arange(0.75, 1.40, 0.004)
    tr = lambda yy: sl.girth(F_, TRUNK, [0, yy, 0], Y)
    sh, hp = J_out[j("left_arm"), 1], J_out[j("left_leg"), 1]
    band = lambda lo, hi: ys[(ys > lo) & (ys < hi)]
    chest_r = band(sh - 0.17, sh - 0.075)
    waist_r, hip_r = band(hp + 0.10, sh - 0.20), band(hp - 0.07, hp + 0.08)
    gir = {k: [tr(v) for v in rr] for k, rr in (("chest", chest_r), ("waist", waist_r), ("hip", hip_r))}
    limb = lambda u, v, t: sl.girth(F_, [u, v], J_out[j(u)] + (J_out[j(v)] - J_out[j(u)]) * t, J_out[j(v)] - J_out[j(u)]) * 100
    sk_v = b.groups["skin"]
    tq = q[sk_v[q].all(1)]
    tri = np.concatenate([tq[:, [0, 1, 2]], tq[:, [0, 2, 3]]])
    vol = float(np.einsum("ij,ij->i", F_[tri[:, 0]], np.cross(F_[tri[:, 1]], F_[tri[:, 2]])).sum() / 6 * 1000)
    upper = sl.points(F_, ["left_arm", "right_arm", "left_shoulder", "right_shoulder", "spine_3"],
                      [0, sh - 0.02, 0], Y)[2]
    height = float(F_[:, 1].max())
    dims = {"height_cm": height * 100, "head_height_crown_chin_cm": head_h * 100, "head_to_body_ratio": height / head_h,
            "shoulder_joint_width_cm": 100 * float(J_out[j("left_arm"), 0] - J_out[j("right_arm"), 0]),
            "shoulder_width_bideltoid_a_pose_cm": 100 * float(np.ptp(upper[:, 0])),
            "chest_circumference_cm": 100 * max(gir["chest"]), "waist_circumference_cm": 100 * min(gir["waist"]),
            "hip_circumference_cm": 100 * max(gir["hip"]), "thigh_circumference_cm": limb("left_leg", "left_knee", 0.35),
            "calf_circumference_cm": max(limb("left_knee", "left_foot", k) for k in (.2, .25, .3, .35, .4)),
            "upper_arm_circumference_cm": limb("left_arm", "left_elbow", 0.5),
            "wrist_circumference_cm": limb("left_elbow", "left_hand", 0.95), "volume_l": vol}
    dims = {k: round(float(v), 2) for k, v in dims.items()}
    print(json.dumps(dims, indent=1))

    # Only body sliders and pose: these reproduce the fit before the head mount.
    z = np.zeros(len(b.names))
    z[sk] = x[:len(sk)] @ b.skel_map
    z[bo] = x[len(sk):]
    z[fc] = zf
    angles = {"arm_abduction_shoulder_to_wrist_deg": round(float(ang(J_out, "left_arm", "left_hand")), 2),
              "upper_arm_abduction_deg": round(float(ang(J_out, "left_arm", "left_elbow")), 2),
              "right_arm_abduction_deg": round(float(ang(J_out, "right_arm", "right_hand")), 2),
              "leg_from_vertical_deg": round(float(ang(J_out, "left_leg", "left_foot")), 2)}
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    info = {"dimensions": dims, "pose": {**angles, "up_axis": "+Z in Blender", "front": "-Y in Blender",
                                         "ground_plane_z_m": round(float(F_[:, 1].min()), 6)},
            "head_transfer": {**corr, "gate1_params_sha256": sha(f"{a.gate1}/gnm_head_params.npz"),
                              "gate1_blend_sha256": sha(f"{a.gate1}/gnm_head_gate1.blend"),
                              "vertices_at_exact_gate1_position": int(exact_h.sum()), "rotation": "none", "scale": 1.0,
                              "translation_m": (t + [0, F_[hmap[0], 1] - target[0, 1], 0]).round(6).tolist(),
                              "blended_below_mid_neck": int((~exact_h).sum()), "max_blend_shift_mm": round(float(err.max()), 2)},
            "photo_fit": {"photo_mm_per_px": round(px_m * 1000, 4), "height_is_assumed_m": HEIGHT,
                          "photo_head_to_body_ratio_with_hair": round(float((floor_px - rows[0]) / (chin_px - rows[0])), 2),
                          "clothing_width_allowance_m": CLOTH,
                          "measurements_cm": [{"name": n_, "fit": round(v_ * 100, 2), "photo": round(t_ * 100, 2)} for n_, v_, t_ in log]},
            "identity_names": b.names, "identity": z.round(5).tolist(), "expression_source": "Gate 1 expression (383)",
            "rotations_axis_angle_world": {k: np.round(v, 5).tolist() for k, v in rot.items()},
            "bilateral_symmetry": "body template, bases and weights averaged with their mirror; the Gate 1 head keeps its asymmetry",
            "vertex_count": nv, "triangle_count": int(2 * len(q)), "fit_time_sec": round(time.time() - t0, 1), "fit_device": "cpu"}
    with open(f"{a.dir}/track_a_params.json", "w") as f:
        json.dump(info, f, indent=1)
    np.savez_compressed(f"{a.dir}/track_a_params.npz", identity=z, expression=p["expression"], vertices=F_, joints=J_out,
                        head_map=hmap, exact_head=exact_h, gate1_vertices=G1, joint_names=np.array(b.joints))
    ims = [shade(F_, q[b.groups["skin"][q].all(1)], k, span=1.72, centre=(0, 0.82, 0))[0] for k in (0, 45, 90, 180)]
    sheet(ims).save(f"{a.dir}/fit_preview.png")
    sq, hd, ft = q[b.groups["skin"][q].all(1)], J_out[j("left_hand")], J_out[j("left_foot")]
    zoom = lambda az, span, c: shade(F_, sq, az, size=(620, 620), span=span, centre=c)[0]
    neck_c = (0, J_out[j("neck"), 1] + 0.04, J_out[j("neck"), 2] + 0.03)
    top = sheet([zoom(k, 0.42, neck_c) for k in (0, -45, 90, 180)])
    low = sheet([zoom(0, 0.30, hd - [0, 0.07, 0]), zoom(70, 0.30, hd - [0, 0.07, 0]), zoom(17, 0.30, ft + [0, 0, 0.05]),
                 zoom(95, 0.32, ft + [0, 0, 0.05])])
    both = np.concatenate([np.asarray(top), np.asarray(low)])
    Image.fromarray(both).save(f"{a.dir}/fit_details.png")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
