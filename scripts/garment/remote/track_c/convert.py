#!/usr/bin/env python3
"""Track C conversion of one garment on the H200 (CPU only): template + silhouette -> photo bake -> fit_garment.py. Never a verdict.

  render-python convert.py --garment blazer|skirt|shirt --mode 1|2 --out <dir> [--runs 2]

Run 1 in a fresh process is the cold start (from process creation), run 2 in the same process the warm time.
Input cutouts are copied to the staging folder only while a run needs them.
"""
import argparse
import json
import os
import shutil
import sys
import time

import bpy  # noqa: F401  first: provides mathutils
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase1"), os.path.join(HERE, "..")]
import body_fit as bf  # noqa: E402
import build_gnm_templates as T  # noqa: E402
import fit_garment  # noqa: E402
import hygiene  # noqa: E402
import project_photo as pp  # noqa: E402

SHARED = "/home/higgs/garment-bench/shared_inputs"
FABRIC = {"blazer": "wool_blazer", "skirt": "tweed_skirt", "shirt": "cotton_shirt"}
H_FINE = {"blazer": 0.0075, "shirt": 0.0075, "skirt": 0.0080}
H_WEB = {"blazer": 0.0150, "shirt": 0.0148, "skirt": 0.0118}
CLOSEUP = {"blazer": [0.062, 1.215], "shirt": [0.045, 1.285], "skirt": [0.06, 0.965]}
LICENSES = [{"name": "OpenCV 5.1", "license": "Apache-2.0"}, {"name": "NumPy, SciPy", "license": "BSD-3-Clause"}]


def process_age():
    with open("/proc/self/stat") as f:
        start = int(f.read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
    with open("/proc/uptime") as f:
        return float(f.read().split()[0]) - start


def pack_mesh(panels, rects):
    v, f, uv, cu, main = T.triangles(panels, rects)
    return dict(v=v, f=f, uv=uv, cloth_uv=cu, main=main)


def save_png(path, rgb, srgb_bgr):
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(path, a if srgb_bgr else a[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def convert(kind, mode, out):
    t = [time.time()]
    lap = lambda: (t.append(time.time()), round(t[-1] - t[-2], 3))[1]
    name = f"{kind}_mode{mode}"
    sec, work = {}, os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    with hygiene.staged_job(f"track_c_{name}") as job:
        cut = os.path.join(job, "cutouts")
        os.makedirs(cut)
        meta_file = shutil.copy(f"{SHARED}/gate1_garment/garment_meta.json", job)
        views = ("front", "back")[:mode]
        for v in views:
            for s in ("delit_rgba", "mask", "inner"):
                shutil.copy(f"{SHARED}/gate1_garment/cutouts/{kind}_{v}_{s}.png", cut)
        with open(meta_file) as f:
            meta = json.load(f)["garments"][kind]
        photos = {v: T.Photo(cut, f"{kind}_{v}") for v in views}
        body = bf.Body("base")
        sec["load"] = lap()
        lj = f"{SHARED}/mannequin/mannequin_landmarks.json"
        fine, rep = T.build(kind, meta, photos, lj, body, H_FINE[kind])
        web, _ = T.build(kind, meta, photos, lj, body, H_WEB[kind])
        sec["template"] = lap()
        base, nrm, rects, bake = pp.bake(kind, fine, photos, rep["metres_per_pixel"])
        for k, img in (("base_color", base), ("normal", nrm)):
            save_png(f"{work}/{k}.png", img, k == "base_color")
            small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            save_png(f"{work}/{k}_web.png", small, k == "base_color")
        np.savez(f"{work}/template.npz", **pack_mesh(fine, rects), **{"web_" + k: v for k, v in pack_mesh(web, rects).items()})
        with open(f"{work}/licenses.json", "w") as f:
            json.dump(LICENSES, f)
        sec["bake"] = lap()
        argv, stdout = sys.argv, sys.stdout
        sys.argv = ["fit_garment.py", "--template", f"{work}/template.npz", "--slot", T.SLOT[kind], "--fabric", FABRIC[kind], "--meta", meta_file,
                    "--textures-dir", work, "--licenses", f"{work}/licenses.json", "--out-blend", f"{out}/{name}.blend", "--out-glb", f"{out}/{name}.glb"]
        try:
            fit_garment.main()
        finally:
            sys.argv, sys.stdout = argv, stdout
        sec["fit"] = lap()
    return rep, bake, sec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", choices=sorted(FABRIC), required=True)
    ap.add_argument("--mode", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    times, stages = [], []
    for i in range(a.runs):
        t0 = time.time()
        rep, bake, sec = convert(a.garment, a.mode, out)
        times.append(round(process_age() if i == 0 else time.time() - t0, 2)), stages.append(sec)
    cold, warm = times[0], times[1] if len(times) > 1 else None
    stats = {"cold_start_sec": cold, "warm_infer_sec": warm, "stages_sec": stages}
    if os.environ.get("GARMENT_STATS_JSON"):
        with open(os.environ["GARMENT_STATS_JSON"], "w") as f:
            json.dump(stats, f)
    name = f"{a.garment}_mode{a.mode}"
    with open(f"{out}/{name}_extra.json") as f:
        extra = json.load(f)
    extra.update(cold_start_sec=cold, warm_infer_sec=warm, closeup_xz=CLOSEUP[a.garment])
    with open(f"{out}/{name}_extra.json", "w") as f:
        json.dump(extra, f)
    with open(f"{out}/{name}_template_report.json", "w") as f:
        json.dump({"garment": a.garment, "mode": a.mode, "gate_verdict": None, "template": rep, "bake": bake, **stats}, f, indent=1)
    print("[convert]", json.dumps(stats))


if __name__ == "__main__":
    main()
