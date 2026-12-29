#!/usr/bin/env python3
"""24-frame motion (24 fps) of the frozen base mannequin on the GNM Body skeleton. CPU only.

  build_dynamic_motion.py --out outputs/phase25/work/body_motion_24f.npz

Frames 0-11: both arms +45 degrees (peak F06) with clavicle follow-through. Frames 12-23: walk in place, left leg forward
at F15, crossover F18, right leg forward F21. The motion is a continuous function of time (`Motion.at`), so the cloth
simulator samples substeps from the same curves instead of interpolating posed vertices.

Coordinates: Blender (+Z up, -Y front, +X subject-left), metres. Joint rotations are about world axes, as in body_model.Body.pose.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

GB = "/home/higgs/garment-bench"
PRESETS = f"{GB}/shared_inputs/mannequin/mannequin_presets.npz"
FRAMES, FPS = 24, 24

FEET = ("left_foot", "left_toe_base", "right_foot", "right_toe_base")


def clamp_spline(t, v):
    return CubicSpline(t, v, bc_type="clamped")


def curves():
    """Degrees over frame time. Sagittal angles: + = forward for hip and arm, + = bend for the knee, + = toes up for the ankle."""
    arm = PchipInterpolator([-1, 0, 6, 11, 24], [0, 0, 1, 0, 0])
    ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 6 if t <= 6 else (11 - t) / 5, 0, 1))
    clav = lambda t: ease(np.clip(t - 0.5, 0, 11)) * 0.35 + ease(t) * 0.65  # follows the arm by half a frame
    keep = lambda f: (lambda t: float(f(t)) if t > 12 else 0.0)
    stride = clamp_spline([12, 15, 18, 21, 23], [0, 1, 0, -1, 0])
    # joint: value per (12 ... 23); right leg is the mirrored half cycle
    kl = PchipInterpolator([12, 13.5, 15, 16.5, 18, 19.5, 21, 22, 23], [0, 34, 8, 10, 4, 5, 12, 18, 3])
    kr = PchipInterpolator([12, 13.5, 15, 16.4, 17.8, 19.5, 21, 22, 23], [0, 5, 12, 32, 42, 28, 8, 9, 3])
    # world pitch of the foot (+ = toes up), turned into ankle angles in at()
    fl = PchipInterpolator([12, 13.5, 15, 16.5, 18, 19.5, 21, 22, 23], [0, -14, 12, 0, 0, -6, -42, -30, -2])
    fr = PchipInterpolator([12, 13.5, 15, 16.4, 17.8, 19.5, 21, 22, 23], [0, -10, -42, -42, -24, 0, 12, 4, 0])
    return dict(arm=ease, clav=clav, stride=keep(stride), kl=keep(kl), kr=keep(kr), fl=keep(fl), fr=keep(fr))


class Motion:
    def __init__(self):
        z = np.load(PRESETS)
        self.v0, self.quads, self.J = z["base"].astype(float), z["quads"], z["joints_base"].astype(float)
        self.ext, self.dom = z["skin_exterior"], z["dominant_joint"]
        self.names = [str(x) for x in z["joint_names"]]
        self.W = z["skinning_weights"].astype(np.float64)
        self.W /= self.W.sum(1, keepdims=True)
        path = sorted(glob.glob(f"{os.environ.get('HF_HOME', GB + '/cache/hf')}/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_body.npz"))[-1]
        g = np.load(path)
        assert [str(x) for x in g["joint_names"]] == self.names, "joint order differs from gnm_body.npz"
        self.parents = np.asarray(g["joint_parent_indices"]).astype(int)
        self.c = curves()
        feet = np.isin(self.dom, [self.names.index(n) for n in FEET]) & self.ext
        self._feet = np.flatnonzero(feet)
        t = np.linspace(0, FRAMES, FRAMES * 8 + 1)
        self.floor0 = self.v0[self._feet, 2].min()
        lift = [self.floor0 - self.skin(self.fk(x, 0.0), self._feet)[:, 2].min() for x in t]
        lift = np.convolve(np.pad(lift, 24, mode="edge"), np.hanning(25) / np.hanning(25).sum(), "same")[24:-24]
        self.lift = CubicSpline(t, lift)  # pelvis height that keeps the lower foot on the ground, smoothed over 3 frames

    def rotations(self, t):
        c, r = self.c, {}
        X = lambda a: Rotation.from_euler("x", a, degrees=True).as_matrix()
        Y = lambda a: Rotation.from_euler("y", a, degrees=True).as_matrix()
        Z = lambda a: Rotation.from_euler("z", a, degrees=True).as_matrix()
        s, up = c["stride"](t), c["arm"](t)
        pelvis_yaw, roll = -5.0 * s, 2.0 * s  # +Z yaw brings subject-left backwards; left hip forward needs a negative yaw
        r["hips"] = Z(pelvis_yaw) @ Y(roll)
        r["spine_1"] = Z(-pelvis_yaw * 0.5) @ Y(-roll * 0.5)
        r["spine_2"] = Z(-pelvis_yaw * 0.6) @ Y(-roll * 0.5)
        r["spine_3"] = Z(-pelvis_yaw * 0.5)
        r["neck"] = Z(pelvis_yaw * 0.6)
        for side, sg, knee, foot in (("left", 1, c["kl"](t), c["fl"](t)), ("right", -1, c["kr"](t), c["fr"](t))):
            hip = 22.0 * s * sg
            r[f"{side}_leg"] = X(-hip)            # forward = -Y
            r[f"{side}_knee"] = X(knee)
            r[f"{side}_foot"] = X(-foot + hip - knee)  # world pitch of the foot = `foot`
            r[f"{side}_toe_base"] = X(0.75 * min(foot, 0.0))  # toes stay near the ground when the heel is up
            cl = 9.0 * c["clav"](t)
            r[f"{side}_shoulder"] = Y(-cl * sg)
            swing = -18.0 * s * sg                # opposite to the leg of the same side
            r[f"{side}_arm"] = X(-swing) @ Y(-(45.0 * up - 9.0 * c["clav"](t)) * sg)
            r[f"{side}_elbow"] = X(-0.45 * max(swing, 0.0))
        return r

    def fk(self, t, lift=None):
        """(64, 4, 4) transforms from the A-pose to time t (in frames)."""
        rot, n = self.rotations(t), len(self.J)
        G, P = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
        s = self.c["stride"](t)
        sway = np.array([0.006 * np.sin(np.pi * np.clip((t - 12) / 11, 0, 1)) * s, 0, float(self.lift(t)) if lift is None else lift])
        for i, name in enumerate(self.names):
            p = self.parents[i]
            R = rot.get(name, np.eye(3))
            G[i] = R if p < 0 else G[p] @ R
            P[i] = self.J[i] + sway if p < 0 else P[p] + G[p] @ (self.J[i] - self.J[p])
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, :3, :3], T[:, :3, 3] = G, P - np.einsum("jab,jb->ja", G, self.J)
        return T

    def skin(self, T, idx=slice(None), v=None, W=None):
        v = self.v0 if v is None else v
        W = self.W if W is None else W
        M = np.tensordot(W[idx], T[:, :3], 1)
        return np.einsum("vab,vb->va", M[:, :, :3], v[idx]) + M[:, :, 3]

    def joints(self, T):
        return np.einsum("jab,jb->ja", T[:, :3, :3], self.J) + T[:, :3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = Motion()
    T = np.stack([m.fk(float(k)) for k in range(FRAMES)])
    V = np.stack([m.skin(x) for x in T])
    q = m.quads[m.ext[m.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    J = np.stack([m.joints(x) for x in T])
    k = m.names.index
    # checks
    bones = [(i, p) for i, p in enumerate(m.parents) if p >= 0]
    bl = np.array([[np.linalg.norm(j[i] - j[p]) for i, p in bones] for j in J])
    head = m.W[:, [k("head"), k("left_eye"), k("right_eye")]].sum(1) > 0.999
    def rigid_err(P, Q):
        a0, b0 = P - P.mean(0), Q - Q.mean(0)
        u, _, vt = np.linalg.svd(a0.T @ b0)
        d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        return np.linalg.norm(a0 @ (u @ d @ vt) - b0, axis=1).max()
    ang = lambda j, s: np.degrees(np.arccos(np.clip(-(j[k(s + "_hand")] - j[k(s + "_arm")])[2] / np.linalg.norm(j[k(s + "_hand")] - j[k(s + "_arm")]), -1, 1)))
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    l0 = np.linalg.norm(m.v0[e[:, 0]] - m.v0[e[:, 1]], axis=1)
    stretch = np.array([np.percentile(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) / l0, 99.9) for v in V])
    hip = lambda j, s: np.degrees(np.arctan2(-(j[k(s + "_knee")] - j[k(s + "_leg")])[1], -(j[k(s + "_knee")] - j[k(s + "_leg")])[2]))
    report = {
        "frames": FRAMES, "fps": FPS, "f00_equals_frozen_mannequin_max_mm": round(float(np.abs(V[0] - m.v0).max() * 1000), 5),
        "bone_length_change_max_mm": round(float(np.abs(bl - bl[0]).max() * 1000), 6),
        "head_rigid_vertices": int(head.sum()), "head_distortion_max_mm": round(max(rigid_err(V[0][head], v[head]) for v in V) * 1000, 6),
        "arm_from_vertical_deg": {f"F{f:02d}": round(float(ang(J[f], "left")), 1) for f in (0, 3, 6, 9, 11)},
        "hip_flexion_deg_left_right": {f"F{f:02d}": [round(float(hip(J[f], s) - hip(J[0], s)), 1) for s in ("left", "right")] for f in (12, 15, 18, 21, 23)},
        "knee_max_deg": round(max(float(m.c["kr"](x)) for x in np.linspace(12, 23, 111)), 1),
        "pelvis_height_change_mm": [round(float((j[0] - J[0][0])[2] * 1000), 1) for j in J],
        "lowest_foot_mm": [round(float((v[m._feet, 2].min() - m.floor0) * 1000), 1) for v in V],
        "skin_edge_stretch_p99_9_max": round(float(stretch.max()), 3), "worst_stretch_frame": int(stretch.argmax()),
        "max_vertex_speed_m_s": round(float(np.linalg.norm(np.diff(V, axis=0), axis=2).max() * FPS), 2),
        "nan": bool(np.isnan(V).any())}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, verts=V.astype(np.float32), joint_transforms=T.astype(np.float32), joints=J.astype(np.float32),
                        collider_triangles=tri.astype(np.int32), joint_names=np.array(m.names), joint_parents=m.parents)
    with open(a.out.replace(".npz", "_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
