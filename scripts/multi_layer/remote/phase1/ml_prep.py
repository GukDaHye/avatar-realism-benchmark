#!/usr/bin/env python3
"""Gate 1 preprocessing of the six photos: SAM 2.1, edges, opening mask, de-lighting. envs/prep.

  ml_prep.py --samples assets/samples --out <dir>      under gpu_lock_h200.sh and vram_monitor_ml.py

The tee goes through the unchanged Part 3 code (scripts/overfit_tee/remote/phase1). Photos are staged under tmp/inputs/ml_prep-*
and always deleted. SAM runs photo after photo; the image work runs in one process per garment afterwards.
"""
import argparse
import json
import os
import shutil
import sys
import time

BOOT = time.time() - (float(open("/proc/uptime").read().split()[0]) - int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK"))
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(SCRIPTS, "overfit_tee", "remote", "phase1")]
import ml_guard  # noqa: E402

os.environ["GARMENT_STAGING_DIR"] = os.environ.get("ML_TEST_STAGING_DIR") or os.environ.get("ML_STAGING_DIR") or f"{ml_guard.GB}/tmp/inputs"       # hygiene.py reads it at import
import multiprocessing as mp  # noqa: E402
from multiprocessing.pool import ThreadPool  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ml_image as mi  # noqa: E402
import ml_meta  # noqa: E402
import tee_image as ti  # noqa: E402
import tee_prep as tp  # noqa: E402
from hygiene import residuals, staged_job  # noqa: E402
from photo_specs import PHOTOS  # noqa: E402

FILES = {"top_front": "tee_lettering_front.jpg", "top_back": "tee_lettering_back.jpg", **{n: n + ".png" for n in PHOTOS}}


def segment(seg, im8, pos, neg):
    """Two passes: the second one gets the first low-resolution mask as an extra prompt."""
    t = seg.torch
    kw = dict(point_coords=np.array(pos + neg, np.float32), point_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32), multimask_output=False)
    with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
        _, _, low = seg.p.predict(return_logits=True, **kw)
        m, s, _ = seg.p.predict(return_logits=True, mask_input=low, **kw)
    t.cuda.synchronize()
    return m[0].astype(np.float32), float(s[0])


def run_sam(seg, name, im8):
    if name.startswith("top"):
        m, s = seg(im8, tp.garment_box(im8))
        return {"garment": (m, s)}
    with seg.torch.inference_mode(), seg.torch.autocast("cuda", dtype=seg.torch.bfloat16):
        seg.p.set_image(im8)
    q = PHOTOS[name]
    return {"garment": segment(seg, im8, q["pos"], q["neg"]), **{k: segment(seg, im8, v["pos"], v["neg"]) for k, v in q["regions"].items()}}


gray = lambda path, a: cv2.imwrite(path, np.uint8(np.clip(a, 0, 1) * 255 + 0.5))


def top(photo, raw, out):
    """Part 3 Mode 2 steps with new file names."""
    chroma, rep, meta = None, {}, {}
    for side in ("front", "back"):
        s = tp.silhouette(photo["top_" + side], *raw["top_" + side]["garment"])
        cv = ti.Canvas(s["poly"])
        s["alpha_up"] = ti.raster(cv.points(s["poly"]), ti.CANVAS)
        front = side == "front"
        k, label = ti.ink_coverage(s["im8"], s["alpha"]) if front else (np.zeros(s["alpha"].shape, np.float32), None)
        k_up = ti.upscale_ink(k, cv) * (s["alpha_up"] > 0.5) if front else np.zeros(ti.CANVAS[::-1], np.float32)
        tp.write(f"{out}/top_{side}_cutout_rgba.png", tp.cutout(s, cv, k, k_up), s["alpha_up"])
        _, good = ti.cloth_layer(s["im8"], s["alpha"], k)
        if front:
            chroma = np.median(ti.lin(s["im8"].astype(np.float32) / 255)[good], 0)
        de, _, good = tp.delit(s, k, k_up, cv, chroma, np.random.default_rng(11 if front else 12), label)
        tp.write(f"{out}/top_{side}_delit_2k.png", de)
        gray(f"{out}/top_{side}_mask_2k.png", s["alpha_up"])
        if front:
            gray(f"{out}/top_ink_mask_2k.png", k_up)
            np.savez_compressed(f"{out}/_top_ink.npz", k=(k * 255 + 0.5).astype(np.uint8))
        L = ti.lab(s["im8"].astype(np.float32) / 255)
        rep["top_" + side] = {**s["report"], "photo_lr_delta_L": round(ti.lr_delta(L[..., 0], good), 3), "photo_fabric_lab_median": np.median(L[good], 0).round(2).tolist(), "outline_photo_px": s["poly"].round(2).tolist(),
                              "canvas": {"scale": ti.SCALE, "translate": cv.t.round(3).tolist(), "size": list(ti.CANVAS)}}
        meta["top_" + side] = tp.garment_meta(s["poly"], cv)
        if front:
            meta["top_front"].update(tp.neckline(s["im8"], s["poly"], label)["meta"])
    return rep, meta


def coloured(kind, photo, raw, out):
    """Trousers or blazer, front and back together: they share one colour target."""
    st, rep, meta = {}, {}, {}

    def cut_out(side):
        n = f"{kind}_{side}"
        im, q = photo[n], PHOTOS[n]
        alpha, info = mi.silhouette(im, raw[n]["garment"][0])
        info["sam2_score"] = round(raw[n]["garment"][1], 4)
        parts, inner = {}, np.zeros(alpha.shape, bool)
        if q["regions"]:
            names = list(q["regions"])
            z = np.stack([raw[n][k][0] for k in names])
            rough = mi.fill_small((z.max(0) > 0) & (alpha > 0.5), 600)
            inner, e = mi.region_edge(im, rough, alpha, tall=kind == "jacket")
            info["inner_region_edge"] = {**e, "sam2_scores": {k: round(raw[n][k][1], 4) for k in names}, "moved_by_colour_pixels": int((inner ^ rough).sum())}
            lab = z.argmax(0)
            parts = {k: inner & (lab == i) for i, k in enumerate(names)}
        L = mi.LAB(im)
        shell = (alpha > 0.5) & ~inner
        ext, good = mi.clean_edge(L, shell, keep=mi.discs(shell.shape, q["buttons"], 2))
        cloth = good & ~mi.discs(good.shape, q["buttons"], 3)
        st[side] = dict(n=n, im=im, L=L, alpha=alpha, inner=inner, parts=parts, ext=ext, good=good, med=np.median(L[cloth], 0), info=info, q=q)

    def finish(side):
        s = st[side]
        n, cv = s["n"], mi.Canvas(s["alpha"])
        de, cloth = mi.delight(s["ext"], s["good"], s["q"]["buttons"], target)
        up = cv.mask(s["alpha"])
        cut = s["ext"].copy()
        inner_up = None
        shell_de = de.copy()
        if s["inner"].any():
            iext, igood = mi.clean_edge(s["L"], s["inner"], 2)
            cut[s["inner"]] = iext[s["inner"]]
            # inside of the garment: the light field goes, deep shade is limited, sheen folds of the satin stay
            t_in = np.median(s["L"][igood], 0)
            y = np.log(np.maximum(ti.ystar(iext[..., 0]), 1e-4))
            low = mi.masked(np.clip(y, -4.6, 0), igood.astype(np.float32), 40)
            lum = ti.lstar(np.exp(np.log(ti.ystar(t_in[0])) + (y - low)))
            de[s["inner"]] = np.dstack([lum, iext[..., 1:]])[s["inner"]]
            inner_up = cv.mask(mi.soft_region(s["inner"], s["alpha"])) * (up > 0.01)
        rng = np.random.default_rng(len(n))
        # sheet colours are resampled with the shell continued under the opening, so no lining colour bleeds over the lapel edge
        a = 0 if inner_up is None else inner_up[..., None]
        two = lambda x, y: x if inner_up is None else x * (1 - a) + y * a
        rgb = lambda q: cv.image(mi.rgb_from_lab(q))
        inner_cut, inner_de = cut, de
        if inner_up is not None:                     # and the lining colour continued under the lapel for the other side
            inner_cut = iext
            w = s["inner"].astype(np.float32)
            inner_de = np.where(s["inner"][..., None], de, mi.mean3(de, w, 2.5))
        tp.write(f"{out}/{n}_cutout_rgba.png", np.uint8(np.clip(two(rgb(s["ext"]), rgb(inner_cut)), 0, 1) * 255 + 0.5), up)
        shell_rgb = np.clip(rgb(shell_de), 0, 1)
        tp.write(f"{out}/{n}_delit_2k.png", ti.dither8(np.clip(two(shell_rgb, rgb(inner_de)), 0, 1), rng))
        gray(f"{out}/{n}_mask_2k.png", up)
        if inner_up is not None:
            tp.write(f"{out}/{n}_shell_delit_2k.png", ti.dither8(shell_rgb, rng))
            what = {"jacket_front": "opening", "bottom_front": "waist_interior"}[n]
            gray(f"{out}/{n}_{what}_mask_2k.png", inner_up)
            gray(f"{out}/{n}_{what}_mask.png", s["inner"].astype(np.float32))
            if kind == "jacket":
                gray(f"{out}/jacket_front_lining_mask_2k.png", cv.mask(mi.G(s["parts"]["lining"].astype(np.float32), 1.6)) * inner_up)
                ln = cv2.erode(s["parts"]["lining"].astype(np.uint8), ti.disk(4)) > 0
                q = s["L"][ln]
                lit = q[q[:, 0] >= np.quantile(q[:, 0], 0.5)]
                r2 = lambda v: np.round(np.asarray(v, float), 2).tolist()
                hexa = lambda v: "#%02x%02x%02x" % tuple(int(c * 255 + 0.5) for c in mi.rgb_from_lab(np.array([[v]], np.float32))[0, 0])
                s["info"]["lining"] = {"pixels": int(ln.sum()), "lab_median_all": r2(np.median(q, 0)), "lab_median_lit_half": r2(np.median(lit, 0)), "L_p10_p50_p90": r2(np.percentile(q[:, 0], [10, 50, 90])),
                                       "srgb_hex_median_all": hexa(np.median(q, 0)), "srgb_hex_lit_half": hexa(np.median(lit, 0)), "parts_px": {k: int(v.sum()) for k, v in s["parts"].items()},
                                       "neck_facing_lab_median": r2(np.median(s["L"][s["parts"]["neck_facing"]], 0)), "hem_strip_lab_median": r2(np.median(s["L"][s["parts"]["hem_strip"]], 0))}
        np.savez_compressed(f"{out}/_{n}.npz", alpha=(s["alpha"] * 255 + 0.5).astype(np.uint8), inner=s["inner"], cloth=cloth, sam=raw[n]["garment"][0] > 0)
        rep[n] = {**s["info"], "photo_lr_delta_L": round(ti.lr_delta(s["L"][..., 0], cloth), 3), "photo_fabric_lab_median": s["med"].round(2).tolist(), "shared_target_lab": target.round(2).tolist(),
                  "canvas": {"scale": mi.SCALE, "translate": cv.t.round(3).tolist(), "size": list(mi.CANVAS)}}
        m, lm = s["alpha"] > 0.5, s["q"]["landmarks"]
        meta[n] = ml_meta.trousers(m, s["inner"] if side == "front" else None) if kind == "bottom" else ml_meta.blazer(m, lm, s["inner"] if side == "front" else None, s["q"]["buttons"])
        meta[n]["landmarks_photo_px_read_by_eye"] = {k: [list(p) for p in v] for k, v in lm.items()}
        meta[n]["buttons_photo_px_x_y_radius"] = [list(b) for b in s["q"]["buttons"]]
    with ThreadPool(2) as pool:                       # OpenCV and numpy release the interpreter lock
        pool.map(cut_out, ("front", "back"))
        target = (st["front"]["med"] + st["back"]["med"]) / 2
        pool.map(finish, ("front", "back"))
    return rep, meta


def work(a):
    kind, photo, raw, out = a
    cv2.setNumThreads(4)
    return top(photo, raw, out) if kind == "top" else coloured(kind, photo, raw, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fail-at", choices=["segment", "delight"], help="raise there (hygiene test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with staged_job("ml_prep") as job:
        photo = {}
        for n, f in FILES.items():
            p = os.path.join(job, f)
            shutil.copyfile(os.path.join(a.samples, f), p)
            photo[n] = tp.read_photo(p)
        t = time.time()
        seg = tp.Segmenter()
        load, raw, per = time.time() - t, {}, {}
        for i, (n, im) in enumerate(photo.items()):
            raw[n] = run_sam(seg, n, im)
            if i == 0:
                cold = time.time() - BOOT             # process start -> first mask
                if a.fail_at == "segment":
                    raise RuntimeError("forced failure after the first mask")
        cuda = seg.torch.cuda
        for n, im in photo.items():
            cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(3):
                t = time.time()
                run_sam(seg, n, im)
                ts.append(time.time() - t)
            per[n] = {"warm_infer_sec": round(float(np.median(ts)), 4), "torch_peak_allocated_gb": round(cuda.max_memory_allocated() / 2**30, 3), "prompted_masks": len(raw[n])}
        timing = {"cold_start_sec": round(cold, 3), "warm_infer_sec": round(float(np.median([q["warm_infer_sec"] for q in per.values()])), 4), "model_load_sec": round(load, 3), "precision": "bf16 autocast", "per_photo": per}
        if os.environ.get("ML_STATS_JSON"):
            with open(os.environ["ML_STATS_JSON"], "w") as f:
                json.dump({k: timing[k] for k in ("cold_start_sec", "warm_infer_sec")}, f)
        modules = sorted({m.split(".")[0] for m in sys.modules})
        del seg
        if a.fail_at == "delight":
            raise RuntimeError("forced failure before de-lighting")
        t = time.time()
        jobs = [(k, {n: v for n, v in photo.items() if n.startswith(k)}, {n: v for n, v in raw.items() if n.startswith(k)}, a.out) for k in ("top", "bottom", "jacket")]
        with mp.get_context("spawn").Pool(3) as pool:
            res = pool.map(work, jobs)
        timing["cpu_image_sec"] = round(time.time() - t, 2)
    images, meta = {}, {}
    for r, m in res:
        images.update(r), meta.update(m)
    out = {"gate_verdict": None, "model": {"name": "facebook/sam2.1-hiera-large", "license": "Apache-2.0"}, "input_files": FILES, "timing": timing, "temp_input_residuals": residuals(), "images": images, "meta": meta, "loaded_modules": modules}
    with open(f"{a.out}/prep_run.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"timing": timing, "residuals": out["temp_input_residuals"], "images": {n: {k: v for k, v in q.items() if k != "outline_photo_px"} for n, q in images.items()}}, indent=1))


if __name__ == "__main__":
    main()
