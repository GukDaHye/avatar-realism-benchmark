#!/usr/bin/env python3
"""How much does loose clothing change the estimated body? Fitted (reference) vs loose, both in the same A-pose. CPU."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trackb_geometry as g  # noqa: E402


def compare(fit, loose, samples=40000):
    """fit / loose: dicts with verts, joints, faces, arm_mask (A-posed MHR, Blender frame, pelvis on the Z axis)."""
    tris = np.asarray(fit["faces"])
    if not np.array_equal(tris, loose["faces"]):
        raise ValueError("fitted and loose bodies must share the MHR topology")
    arm = np.asarray(fit["arm_mask"])
    n = g.collar_normal(25.0)
    collar = lambda b: (b["joints"][g.J["neck"]] * [0, 1, 1] + [0, 0, 0.01], n)
    mf, ml = (g.body_measurements(b["verts"], b["joints"], tris, arm, collar(b)) for b in (fit, loose))
    k = mf["height_cm"] / ml["height_cm"]
    scaled = {"verts": loose["verts"] * k, "joints": loose["joints"] * k}
    ms = g.body_measurements(scaled["verts"], scaled["joints"], tris, arm, collar(scaled))
    pct = lambda a, b: round(100 * (b - a) / a, 3)
    table = {key: {"fitted": mf[key], "loose": ml[key], "delta": round(ml[key] - mf[key], 3),
                   "delta_pct": pct(mf[key], ml[key]), "delta_pct_height_normalised": pct(mf[key], ms[key])}
             for key in mf}

    pelvis = lambda b: b["verts"] - b["joints"][g.J["pelvis"]]
    vf, vl, raw = pelvis(fit), pelvis(scaled), pelvis(loose)
    o, _ = collar(fit)
    body = (((vf + fit["joints"][g.J["pelvis"]] - o) @ n)[tris] < 0).all(1)
    d = (vl - vf) * 1000
    nrm = np.zeros_like(vf)
    fn = np.cross(vf[tris[:, 1]] - vf[tris[:, 0]], vf[tris[:, 2]] - vf[tris[:, 0]])
    for i in range(3):
        np.add.at(nrm, tris[:, i], fn)
    signed = (d * g._unit(nrm)).sum(1)
    out = {
        "reference": "fitted", "alignment": "same A-pose, pelvis joints matched, loose scaled to the fitted height",
        "height_scale_applied_to_loose": round(float(k), 5), "measurements": table,
        "surface": {"body_without_head": g.surface_distance(vf, vl, tris, body, samples),
                    "full_body": g.surface_distance(vf, vl, tris, None, samples),
                    "body_without_head_unscaled": g.surface_distance(vf, raw, tris, body, samples)},
        "signed_normal_offset_mm": {f"p{q}": round(float(np.percentile(signed[np.unique(tris[body])], q)), 2)
                                    for q in (5, 50, 95)},
        "definitions": {
            "circumference": "convex-hull perimeter of a horizontal section without arms (tape measure)",
            "chest": "43% from spine2 to spine3 joint", "waist": "smallest section between spine0 and spine2 joints",
            "hip": "largest section from 10 cm below to 5 cm above the hip joints",
            "thigh": "35% from hip to knee joint, mean of both legs",
            "shoulder_width": "distance between the shoulder joints",
            "surface distance": f"{samples} surface samples per direction, exact point-to-triangle"}}
    return out, vf, vl, signed


def draw(path, tris, vf, vl, signed, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    ink, soft, bg = "#1f1f1e", "#6b6a66", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#e4e3df", "#e34948", "#8f1f1f"])
    lim = max(5.0, float(np.ceil(np.percentile(np.abs(signed), 98) / 5) * 5))
    norm = TwoSlopeNorm(0, -lim, lim)
    views = {"front": (np.array([1.0, 0, 0]), np.array([0, -1.0, 0])),
             "side": (np.array([0, 1.0, 0]), np.array([1.0, 0, 0])),  # camera on subject-left
             "back": (np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]))}
    fig, ax = plt.subplots(1, 6, figsize=(21, 8.4), facecolor=bg, width_ratios=[1.35, .55, 1.35, 1.35, .55, 1.35])
    lo, hi = min(vf[:, 2].min(), vl[:, 2].min()) - .03, max(vf[:, 2].max(), vl[:, 2].max()) + .03

    def paint(a, v, right, cam, colours=None, **kw):
        t = v[tris]
        fn = g._unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        see = fn @ cam > 0
        o = np.where(see)[0][np.argsort((t.mean(1) @ cam)[see])]
        q = np.stack([t[o] @ right, t[o][..., 2]], -1)
        if colours is None:
            a.add_collection(PolyCollection(q, linewidths=.2, **kw))
        else:
            shade = (.72 + .28 * np.clip(fn[o] @ g._unit(cam + [0, 0, .5]), 0, 1))[:, None]
            c = colours[o].copy()
            c[:, :3] *= shade
            a.add_collection(PolyCollection(q, facecolors=c, edgecolors=c, linewidths=.2))
    heat = cmap(norm(signed[tris].mean(1)))
    for i, (name, (right, cam)) in enumerate(views.items()):
        paint(ax[i], vl, right, cam, facecolors="#eb6834", edgecolors="#eb6834")
        paint(ax[i], vf, right, cam, facecolors="#2a78d6", edgecolors="#2a78d6")
        paint(ax[i + 3], vf, right, cam, heat)
        ax[i].set_title(name, color=soft, fontsize=11)
        ax[i + 3].set_title(name, color=soft, fontsize=11)
    for a in ax:
        a.set_aspect("equal")
        a.set_ylim(lo, hi)
        a.autoscale(axis="x")
        a.margins(x=.03)
        a.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#2a78d6", label="fitted clothes (in front)"),
                        Patch(color="#eb6834", label="loose clothes, visible where larger")],
               loc="lower center", bbox_to_anchor=(.27, .13), ncol=2, frameon=False, labelcolor=ink, fontsize=11)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([.60, .165, .26, .014]), orientation="horizontal")
    cb.set_label("loose minus fitted, along the surface normal (mm). Red: loose is larger", color=ink, fontsize=11)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=soft, length=0)
    m = out["measurements"]
    label = {"height_cm": "Height", "shoulder_width_cm": "Shoulders", "chest_circumference_cm": "Chest",
             "waist_circumference_cm": "Waist", "hip_circumference_cm": "Hip", "thigh_circumference_cm": "Thigh",
             "total_volume_liters": "Volume"}
    unit = lambda k: "L" if "liters" in k else "cm"
    for i, (k, n) in enumerate(label.items()):
        x = .06 + i * .128
        fig.text(x, .075, n, color=soft, fontsize=11)
        fig.text(x, .045, f"{m[k]['fitted']:.1f} → {m[k]['loose']:.1f} {unit(k)}", color=ink, fontsize=12)
        fig.text(x, .018, f"{round(m[k]['delta_pct'], 1) + 0.0:+.1f}%", color=ink, fontsize=12, weight="bold")
    s = out["surface"]["body_without_head"]
    fig.text(.06, .955, "SAM 3D Body: body estimated from fitted vs loose clothing", color=ink, fontsize=17, weight="bold")
    fig.text(.06, .922, f"Same A-pose, pelvis matched, loose scaled ×{out['height_scale_applied_to_loose']:.3f} to equal height. "
             f"Without head: Chamfer {s['chamfer_distance_mm']:.1f} mm, 95% of the surface within {s['hausdorff_p95_mm']:.1f} mm, "
             f"max {s['hausdorff_max_mm']:.1f} mm", color=soft, fontsize=12)
    fig.subplots_adjust(left=.03, right=.98, top=.88, bottom=.2, wspace=.02)
    fig.savefig(path, dpi=110, facecolor=bg)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="folder with apose_fitted.npz and apose_loose.npz")
    a = ap.parse_args()
    fit, loose = (dict(np.load(os.path.join(a.dir, f"apose_{n}.npz"))) for n in ("fitted", "loose"))
    out, vf, vl, signed = compare(fit, loose)
    with open(os.path.join(a.dir, "body_distortion_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    draw(os.path.join(a.dir, "fitted_vs_loose_distortion.png"), fit["faces"], vf, vl, signed, out)
    print(json.dumps({"measurements": out["measurements"], "surface": out["surface"]}, indent=2))


if __name__ == "__main__":
    main()
