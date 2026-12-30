#!/usr/bin/env python3
"""24-frame motion (24 fps) of the frozen mannequin on the GNM Body skeleton. CPU only.

  motion.py --out <dir>      writes body_motion.npz and body_motion_report.json

F00-F07 both arms to 90 degrees (peak F04) and back, F08-F15 one walk-in-place cycle, F16-F23 chest yaw +25 (F18) / -25 (F22).
The curves are continuous in time (`Motion.fk(t)`), so solvers sample substeps from the curves, not from posed vertices.
t = 24 is the rest pose again: the body clip loops. Blender axes (+Z up, -Y front, +X subject-left), metres.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

GB = "/home/higgs/multi-layer-bench"
FRAMES, FPS = 24, 24
REST_ABDUCTION = 38.0
CLAVICLE = 13.0          # degrees of clavicle elevation inside the full raise (scapulohumeral share about 1 : 3)
KEYS = (0, 4, 10, 14, 18, 22)


def rot(axis, a):
    return Rotation.from_euler(axis, a, degrees=True).as_matrix()


class Motion:
    def __init__(self):
        z = np.load(f"{GB}/outputs/mannequin/mannequin_presets.npz")
        self.v0, self.quads, self.J = z["base"].astype(float), z["quads"], z["joints_base"].astype(float)
        self.ext, self.dom, self.names = z["skin_exterior"], z["dominant_joint"], [str(x) for x in z["joint_names"]]
        self.W = z["skinning_weights"].astype(float)
        self.W /= self.W.sum(1, keepdims=True)
        g = np.load(sorted(glob.glob(f"{GB}/cache/hf/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_body.npz"))[-1])
        assert [str(x) for x in g["joint_names"]] == self.names
        self.parents = np.asarray(g["joint_parent_indices"]).astype(int)
        q = self.quads[self.ext[self.quads].all(1)]
        self.skin_quads, self.tri = q, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        a = self.J[self.names.index("left_elbow")] - self.J[self.names.index("left_arm")]
        self.rest_arm = float(np.degrees(np.arctan2(a[0], -a[2])))
        self.raise_ = 90.0 - self.rest_arm                                  # upper arm horizontal at F04
        sp = lambda t, v: CubicSpline(t, v, bc_type="clamped")
        arm = sp([0, 4, 7.6], [0, 1, 0])
        self.arm = lambda t: float(arm(t)) if 0 < t < 7.6 else 0.0
        st = sp([8, 10, 12, 14, 16], [0, 1, 0, -1, 0])
        self.stride = lambda t: float(st(t)) if 8 < t < 16 else 0.0
        tw = sp([16, 18, 20, 22, 24], [0, 1, 0, -1, 0])
        self.twist = lambda t: float(tw(t)) if 16 < t < 24 else 0.0
        T = [8, 9, 10, 11, 12, 13, 14, 15, 16]
        c = lambda v: (lambda f: (lambda t: float(f(t)) if 8 < t < 16 else 0.0))(PchipInterpolator(T, v))
        self.kl, self.kr = c([0, 34, 8, 10, 4, 5, 12, 20, 0]), c([0, 5, 12, 32, 42, 28, 8, 9, 0])      # knee bend
        self.fl, self.fr = c([0, -14, 12, 0, 0, -6, -42, -26, 0]), c([0, -10, -42, -42, -24, 0, 12, 4, 0])  # world pitch of the foot
        feet = np.isin(self.dom, [self.names.index(n) for n in ("left_foot", "left_toe_base", "right_foot", "right_toe_base")]) & self.ext
        self.feet = np.flatnonzero(feet)
        t = np.linspace(0, FRAMES, FRAMES * 8 + 1)
        self.floor0 = self.v0[self.feet, 2].min()
        lift = [self.floor0 - self.skin(self.fk(x, 0.0), self.feet)[:, 2].min() for x in t]
        k = np.hanning(19) / np.hanning(19).sum()
        w = np.clip(np.minimum(t - 8, 16 - t), 0, 1)
        self.lift = CubicSpline(t, np.convolve(np.pad(lift, 9, mode="edge"), k, "valid") * w * w * (3 - 2 * w))

    def rotations(self, t):
        r, s, up, tw = {}, self.stride(t), self.arm(t), 25.0 * self.twist(t)
        yaw, roll = -5.0 * s, 2.0 * s                                      # pelvis: left hip forward needs a negative yaw
        r["hips"] = rot("z", yaw) @ rot("y", roll)
        r["spine_1"] = rot("z", -0.5 * yaw + 0.30 * tw) @ rot("y", -0.5 * roll)
        r["spine_2"] = rot("z", -0.6 * yaw + 0.35 * tw) @ rot("y", -0.5 * roll)
        r["spine_3"] = rot("z", -0.5 * yaw + 0.35 * tw)                    # chest relative to the world: tw - 0.6 yaw
        r["neck"] = rot("z", 0.6 * yaw - 0.45 * tw)                        # the head stays closer to the front
        for side, sg, knee, foot in (("left", 1, self.kl(t), self.fl(t)), ("right", -1, self.kr(t), self.fr(t))):
            hip = 22.0 * s * sg
            r[f"{side}_leg"], r[f"{side}_knee"], r[f"{side}_foot"] = rot("x", -hip), rot("x", knee), rot("x", -foot + hip - knee)
            r[f"{side}_toe_base"] = rot("x", 0.75 * min(foot, 0.0))
            cl = CLAVICLE * up
            r[f"{side}_shoulder"] = rot("y", -cl * sg)
            swing = -18.0 * s * sg                                         # opposite to the leg of the same side
            r[f"{side}_arm"] = rot("x", -swing) @ rot("y", -(self.raise_ * up - cl) * sg)
            r[f"{side}_elbow"] = rot("x", -0.45 * max(swing, 0.0))
        return r

    def fk(self, t, lift=None):
        """(64, 4, 4) transforms from the rest pose to time t (in frames)."""
        R_, n = self.rotations(t), len(self.J)
        G, P = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
        sway = np.array([0.006 * self.stride(t), 0, float(self.lift(t)) if lift is None else lift])
        for i, name in enumerate(self.names):
            p, R = self.parents[i], R_.get(name, np.eye(3))
            G[i] = R if p < 0 else G[p] @ R
            P[i] = self.J[i] + sway if p < 0 else P[p] + G[p] @ (self.J[i] - self.J[p])
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, :3, :3], T[:, :3, 3] = G, P - np.einsum("jab,jb->ja", G, self.J)
        return T

    def skin(self, T, idx=slice(None)):
        M = np.tensordot(self.W[idx], T[:, :3], 1)
        return np.einsum("vab,vb->va", M[:, :, :3], self.v0[idx]) + M[:, :, 3]

    def joints(self, T):
        return np.einsum("jab,jb->ja", T[:, :3, :3], self.J) + T[:, :3, 3]


def vertex_normals(v, f):
    n, fn = np.zeros_like(v), np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def main():
    import geom
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = Motion()
    T = np.stack([m.fk(float(k)) for k in range(FRAMES)])
    V, J = np.stack([m.skin(x) for x in T]), np.stack([m.joints(x) for x in T])
    k, tri = m.names.index, m.tri
    used = np.unique(tri)
    # self-intersection: a point 0.5 mm outside the skin that has winding number 1 lies inside another body part
    prob = used[::3]
    inside = []
    for v in V:
        n = vertex_normals(v, tri)
        inside.append(geom.inside(v[prob] + 5e-4 * n[prob], v, tri))
    inside = np.array(inside)
    new = inside & ~inside[0]
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    l0 = np.linalg.norm(m.v0[e[:, 0]] - m.v0[e[:, 1]], axis=1)
    st = np.array([np.percentile(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) / l0, 99.9) for v in V])
    bones = [(i, p) for i, p in enumerate(m.parents) if p >= 0]
    bl = np.array([[np.linalg.norm(j[i] - j[p]) for i, p in bones] for j in J])
    arm = lambda j, s: (lambda d: float(np.degrees(np.arctan2(np.hypot(d[0], d[1]), -d[2]))))(j[k(s + "_elbow")] - j[k(s + "_arm")])
    yaw = lambda t: float(np.degrees(np.arctan2(t[k("spine_3"), 1, 0], t[k("spine_3"), 0, 0])))
    hip = lambda j, s: float(np.degrees(np.arctan2(-(j[k(s + "_knee")] - j[k(s + "_leg")])[1], -(j[k(s + "_knee")] - j[k(s + "_leg")])[2])))
    fr = lambda x, n=1: {f"F{i:02d}": round(float(q), n) for i, q in enumerate(x)}
    r = {"frames": FRAMES, "fps": FPS, "f00_minus_frozen_mannequin_max_mm": round(float(np.abs(V[0] - m.v0).max() * 1000), 6),
         "upper_arm_from_vertical_deg": fr([arm(j, "left") for j in J]), "clavicle_elevation_peak_deg": CLAVICLE,
         "acromion_rise_f04_mm": round(float((J[4] - J[0])[k("left_arm"), 2] * 1000), 1),
         "chest_yaw_deg_plus_is_left": fr([yaw(t) for t in T]), "hip_flexion_deg_left": fr([hip(j, "left") - hip(J[0], "left") for j in J]),
         "hip_flexion_deg_right": fr([hip(j, "right") - hip(J[0], "right") for j in J]), "pelvis_height_mm": fr([(j[0] - J[0][0])[2] * 1000 for j in J]),
         "lowest_foot_mm": fr([(v[m.feet, 2].min() - m.floor0) * 1000 for v in V]), "bone_length_change_max_mm": round(float(np.abs(bl - bl[0]).max() * 1000), 6),
         "skin_edge_stretch_p99_9_max": round(float(st.max()), 3), "skin_edge_stretch_worst_frame": int(st.argmax()),
         "body_self_intersection_new_points_pct": fr(100 * new.mean(1), 3), "body_self_intersection_joints": {f"F{i:02d}": {m.names[j]: int(c) for j, c in zip(*np.unique(m.dom[prob[x]], return_counts=True))} for i, x in enumerate(new) if x.any()},
         "body_self_intersection_rest_points_pct": round(100 * float(inside[0].mean()), 3),
         "max_vertex_speed_m_s": round(float(np.linalg.norm(np.diff(V, axis=0), axis=2).max() * FPS), 2), "loaded_modules": sorted({x.split(".")[0] for x in sys.modules if not x.startswith("_")})}
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(f"{a.out}/body_motion.npz", verts=V.astype(np.float32), joint_transforms=T, joints=J, triangles=tri, joint_names=np.array(m.names), joint_parents=m.parents)
    with open(f"{a.out}/body_motion_report.json", "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
