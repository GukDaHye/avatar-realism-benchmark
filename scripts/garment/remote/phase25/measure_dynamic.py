#!/usr/bin/env python3
"""24-frame metrics of one garment for both methods. CPU only, render-python (uses the clipping test of /verify unchanged).

  measure_dynamic.py --garment c_blazer [--quick]

Clipping: verify_garment_metrics.clipping on the complete posed skin (no body mask) for every frame; share of the skin vertices
under the cloth where cloth lies inside the body. Also on the web GLB mesh. `clipping_masked` repeats it with the
Mode 2 runtime body mask. Writes work/<garment>/metrics_dynamic.json.
"""
import argparse
import json
import os
import sys

import bpy  # noqa: F401  (must be imported before mathutils)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import p25  # noqa: E402
import verify_garment_metrics as vm  # noqa: E402
from extract_garments import GB  # noqa: E402

FRAMES = 24


class Posed:
    """Body object with the interface clipping() expects, at one frame."""

    def __init__(self, v, z):
        self.v = v.astype(float)
        self.quads = z["quads"][z["skin_exterior"][z["quads"]].all(1)]
        q = self.quads
        fn = np.cross(self.v[q[:, 2]] - self.v[q[:, 0]], self.v[q[:, 3]] - self.v[q[:, 1]])
        n = np.zeros_like(self.v)
        for k in range(4):
            np.add.at(n, q[:, k], fn)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.surface = np.unique(q)
        self.dom, self.joint_names = z["dominant_joint"], [str(x) for x in z["joint_names"]]


def extra(g):
    t, n = g[0], g[2:]
    d = f"{GB}/worktrees/garment-track-{t}/outputs/track_{t}/mode2/{n}"
    return json.load(open(f"{d}/conversion/{n}_mode2_extra.json" if t == "c" else f"{d}/{n}_extra.json"))["body_mask"]["vertex_indices"]


def summary(c):
    p = np.array([x["clipping_pct"] or 0.0 for x in c])
    k = int(p.argmax())
    j = {}
    for x in c:
        for a, b in x["penetrating_by_joint"].items():
            j[a] = max(j.get(a, 0), b)
    return dict(mean=round(float(p.mean()), 4), peak=round(float(p.max()), 4), worst_frame=k, peak_vertices=c[k]["penetrating_vertices"],
                band_vertices=c[k]["coverage_band_vertices"], max_depth_mm=max(x["max_penetration_mm"] for x in c), per_frame=[round(float(x), 3) for x in p], joints_max_vertices=j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    ap.add_argument("--quick", action="store_true", help="no body mask and web passes")
    ap.add_argument("--methods", default="rwt,warp")
    a = ap.parse_args()
    d = f"{p25.WORK}/{a.garment}"
    z = np.load(f"{d}/prepared.npz")
    mz = np.load(f"{GB}/shared_inputs/mannequin/mannequin_presets.npz")
    mo = np.load(f"{p25.WORK}/body_motion_24f.npz")
    B, T, tri = mo["verts"].astype(float), mo["joint_transforms"].astype(float), mo["collider_triangles"]
    bodies = [Posed(b, mz) for b in B]
    surf = [p25.Surface(b, tri) for b in B]
    f, comp, inner = z["f"], z["comp"], z["inner"]
    mask = extra(a.garment)
    main_v = np.flatnonzero(comp == 0)
    # open lower edge of the garment (hem), without cuffs and front edges
    v = z["v"]
    b = np.concatenate(p25.boundary_loops(f[(comp[f] == 0).all(1)], len(v)))
    arm = np.abs(v[b, 0]) > 0.30
    zmin = v[b[~arm], 2].min()
    hem = b[~arm & (v[b, 2] < zmin + 0.035)]
    st = p25.dihedral_setup(z["sf"])
    rig = p25.Embedding(z["sv"], None, v[main_v], np.searchsorted(main_v, f[(comp[f] == 0).all(1)]))  # sim-mesh points on the display mesh
    e, _ = p25.edges(z["sf"])
    old = json.load(open(f"{d}/metrics_dynamic.json")) if os.path.exists(f"{d}/metrics_dynamic.json") else {}
    out = {"garment": a.garment, "methods": old.get("methods", {})}
    hip = [np.linalg.inv(t[0]) for t in T]  # hips joint: body root
    for m, name in (("rwt", "rwt_springbone"), ("warp", "warp_xpbd")):
        if m not in a.methods.split(","):
            continue
        X = np.load(f"{d}/{m}_display.npy").astype(float)
        c = [vm.clipping(bodies[k], X[k], f) for k in range(FRAMES)]
        r = {"clipping": summary(c)}
        if not a.quick:
            r["clipping_masked"] = summary([vm.clipping(bodies[k], X[k], f, mask) for k in range(FRAMES)])
            if os.path.exists(f"{d}/{m}_web.npy"):
                w = np.load(f"{d}/web_mesh.npz")
                Wb = np.load(f"{d}/{m}_web.npy")
                r["clipping_web_glb"] = summary([vm.clipping(bodies[k], Wb[k], w["f"]) for k in range(FRAMES)])
        ga, ge = np.flatnonzero(z["anchor"]), np.flatnonzero(z["ease"])
        ge = ge[:: max(1, len(ge) // 6000)]
        A, E = [surf[k].gap(X[k][ga])[0] * 1000 for k in range(FRAMES)], [surf[k].gap(X[k][ge])[0] * 1000 for k in range(FRAMES)]
        pc = lambda q, p: round(float(np.percentile(q, p)), 2)
        r["air_gap"] = {"rest_f00": {"anchor_median_mm": pc(A[0], 50), "anchor_p5_p95_mm": [pc(A[0], 5), pc(A[0], 95)], "ease_median_mm": pc(E[0], 50), "ease_p75_mm": pc(E[0], 75),
                                     "ease_share_below_5mm_pct": round(100 * float((E[0] < 5).mean()), 1)},
                        "all_frames": {"anchor_median_mm": pc(np.concatenate(A), 50), "anchor_p5_p95_mm": [pc(np.concatenate(A), 5), pc(np.concatenate(A), 95)],
                                       "ease_median_mm": pc(np.concatenate(E), 50), "ease_p75_mm": pc(np.concatenate(E), 75),
                                       "ease_share_below_5mm_pct": round(100 * float((np.concatenate(E) < 5).mean()), 1)}}
        # hem motion in the frame of the hips
        H = np.stack([X[k][hem] @ hip[k][:3, :3].T + hip[k][:3, 3] for k in range(FRAMES)])
        dh = np.linalg.norm((H - H[0])[:, :, :2], axis=2) * 1000
        r["hem"] = dict(swing_amplitude_mm=round(float(np.percentile(dh, 95, axis=1).max()), 1), swing_max_mm=round(float(dh.max()), 1), frame=int(np.percentile(dh, 95, axis=1).argmax()),
                        arm_raise_mm=round(float(np.percentile(dh[:12], 95, axis=1).max()), 1), walk_mm=round(float(np.percentile(dh[12:], 95, axis=1).max()), 1),
                        vertical_mm=round(float(np.percentile(np.abs((H - H[0])[:, :, 2]), 95, axis=1).max() * 1000), 1))
        base = np.load(f"{d}/rwt_nospring_display.npy").astype(float)
        off = X - base
        rel = np.linalg.norm((off - off[0])[:, hem], axis=2) * 1000
        r["hem"]["secondary_vs_plain_skinning_mm"] = round(float(np.percentile(rel, 95, axis=1).max()), 1)
        # curvature and strain on the common even mesh
        S = np.stack([rig(x[main_v]) for x in X])
        ang, wt = p25.dihedral(S, st)
        ok = p25.dihedral(z["sv"], st)[1] < 60
        en = 0.5 * (ang ** 2 * wt)[:, ok].sum(1) / 3
        dyn = 0.5 * ((ang - ang[0]) ** 2 * wt[0])[:, ok].sum(1) / 3
        r["wrinkle_curvature_energy"] = dict(mean=round(float(en.mean()), 1), f00=round(float(en[0]), 1), peak=round(float(en.max()), 1), std_over_time=round(float(en.std()), 2),
                                             dynamic_mean=round(float(dyn[1:].mean()), 2), dynamic_peak=round(float(dyn.max()), 2), dynamic_peak_frame=int(dyn.argmax()))
        l0 = np.linalg.norm(z["sv"][e[:, 0]] - z["sv"][e[:, 1]], axis=1)
        ls = np.linalg.norm(S[:, e[:, 0]] - S[:, e[:, 1]], axis=2) / l0 - 1
        r["edge_strain_pct"] = dict(p5=round(float(np.percentile(ls, 5)) * 100, 1), p95=round(float(np.percentile(ls, 95)) * 100, 1), p99=round(float(np.percentile(ls, 99)) * 100, 1),
                                    worst_frame_p99=round(float(np.percentile(ls, 99, axis=1).max()) * 100, 1), worst_frame=int(np.percentile(ls, 99, axis=1).argmax()))
        r["frame_jump_max_mm"] = round(float(np.linalg.norm(np.diff(X, 2, axis=0), axis=2).max() * 1000), 1)
        out["methods"][name] = r
        q = r["clipping"]
        print(f"{a.garment:9s} {m:4s} clip mean {q['mean']:.3f} peak {q['peak']:.3f} F{q['worst_frame']:02d} ({q['peak_vertices']}/{q['band_vertices']}) depth {q['max_depth_mm']} | web "
              f"{r.get('clipping_web_glb', {}).get('peak')} masked {r.get('clipping_masked', {}).get('peak')} | anchor {r['air_gap']['rest_f00']['anchor_median_mm']}/{r['air_gap']['all_frames']['anchor_p5_p95_mm']} "
              f"ease {r['air_gap']['rest_f00']['ease_median_mm']}/{r['air_gap']['rest_f00']['ease_p75_mm']} <5mm {r['air_gap']['rest_f00']['ease_share_below_5mm_pct']}% | hem {r['hem']} | "
              f"wr {r['wrinkle_curvature_energy']} | strain {r['edge_strain_pct']} | {sorted(q['joints_max_vertices'].items(), key=lambda x: -x[1])[:5]}", flush=True)
    with open(f"{d}/metrics_dynamic.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
