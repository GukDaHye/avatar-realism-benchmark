#!/usr/bin/env python3
"""Gate 1 preprocessing of the white lettering tee: SAM 2.1 + bright-on-bright edge, de-lighting, ink separation. envs/prep.

  tee_prep.py --mode mode1 --front <front.jpg> --out <dir>                     front photo only; the back is synthesised
  tee_prep.py --mode mode2 --front <front.jpg> --back <back.jpg> --out <dir>   both photos

Mode 1 has no way to name a back photo: --back is refused, and nothing here derives a second path. Every photo is read through
one function that logs it (inputs_read in the metrics). Photos are staged under tmp/inputs/tee_prep_* and always deleted.
Run under gpu_lock_h200.sh and vram_monitor_tee.py.
"""
import argparse
import json
import os
import shutil
import sys
import time

BOOT = time.time() - (float(open("/proc/uptime").read().split()[0]) - int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("GARMENT_STAGING_DIR", "/home/higgs/garment-tee-bench/tmp/inputs")  # hygiene.py reads it at import
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "garment", "remote", "phase1")]
import tee_image as ti  # noqa: E402
from hygiene import residuals, staged_job  # noqa: E402
from tee_meta import garment_meta, neckline  # noqa: E402

READ = []


def read_photo(path):
    READ.append(os.path.basename(path))
    with open(path, "rb") as f:
        im = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def garment_box(im8):
    """Everything that differs from the uniform backdrop."""
    d = np.abs(ti.luma(im8) - np.median(ti.luma(im8)[:12])) > 2.5
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    y, x = np.flatnonzero(d.sum(1) > 3), np.flatnonzero(d.sum(0) > 3)
    return [float(x[0] - 4), float(y[0] - 6), float(x[-1] + 4), float(y[-1] + 2)]


class Segmenter:
    """facebook/sam2.1-hiera-large, official code, bf16 autocast."""

    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch = torch
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True, warn_only=True)     # both modes must give the same front
        ckpt = hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", token=False, local_files_only=True)
        self.p = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", ckpt, device="cuda"))

    def __call__(self, im8, box):
        t = self.torch
        x0, y0, x1, y1 = box
        at = lambda u, v: (x0 + u * (x1 - x0), y0 + v * (y1 - y0))
        pos = [at(0.5, 0.15), at(0.5, 0.5), at(0.5, 0.92), at(0.09, 0.25), at(0.91, 0.25), at(0.28, 0.92), at(0.72, 0.92)]
        neg = [at(0.05, 0.75), at(0.95, 0.75), (at(0.5, 0)[0], y1 + 25), (at(0.5, 0)[0], y0 - 40)]
        kw = dict(point_coords=np.array(pos + neg, np.float32), point_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int32),
                  box=np.array(box, np.float32), multimask_output=False)
        with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
            self.p.set_image(ti.stretched(im8))
            _, _, low = self.p.predict(return_logits=True, **kw)
            m, s, _ = self.p.predict(return_logits=True, mask_input=low, **kw)
        t.cuda.synchronize()
        return m[0].astype(np.float32), float(s[0])


def write(path, rgb8, alpha=None):
    im = rgb8 if alpha is None else np.dstack([rgb8, np.uint8(alpha * 255 + 0.5)])
    if alpha is not None:
        im = np.where(im[..., 3:] == 0, 0, im)       # no hidden backdrop colour under transparent pixels
    code = cv2.COLOR_RGB2BGR if im.shape[2] == 3 else cv2.COLOR_RGBA2BGRA
    cv2.imwrite(path, cv2.cvtColor(im.astype(np.uint8), code))


def silhouette(im8, logits, score):
    poly, rep = ti.outline(im8, logits)
    h, w = im8.shape[:2]
    return {"im8": im8, "poly": poly, "alpha": ti.raster(poly, (w, h)), "logits": logits, "report": {"sam2_score": round(score, 4), **rep}}


def cutout(s, cv, k, k_up):
    """Photo tones on the canvas. Edge pixels take the tone of the cloth just inside, never of backdrop or shadow.
    The hue is one value for the whole cloth: the photo stores it in 8-16 px blocks that show as pink and green patches."""
    im = ti.lin(s["im8"].astype(np.float32) / 255)
    good = cv2.erode((s["alpha"] > 0.5).astype(np.uint8), ti.disk(5)) > 0
    good &= cv2.dilate((k > 0).astype(np.uint8), ti.disk(3)) == 0
    w = good.astype(np.float32)
    y = im @ ti.Y
    y = np.where(good, y, ti.masked(y, w, 4))
    hue = np.median(im[good], 0)
    layer = y[..., None] * hue / (hue @ ti.Y)
    ink = np.median(im[k > 0.95], 0) if (k > 0.95).any() else np.zeros(3, np.float32)
    up = np.clip(cv.image(layer), 0, 1)
    return np.uint8(ti.srgb(up * (1 - k_up[..., None]) + ink * k_up[..., None]) * 255 + 0.5)


def delit(s, k, k_up, cv, chroma, rng, label):
    """De-lit albedo on the canvas, opaque everywhere: cloth colour continues under the transparent border (UV bleed)."""
    y, good = ti.cloth_layer(s["im8"], s["alpha"], k, label)
    off = ti.delight(y, good, k)
    up = cv.image(off)
    on = (s["alpha_up"] > 0.99) & (k_up < 0.01)
    up = up - np.median(up[on])
    cloth = ti.white_from(up, chroma)
    ink = ti.srgb(np.full(3, ti.ystar(ti.INK_L), np.float32) * np.array([1.012, 1.0, 0.985], np.float32))
    a = k_up[..., None]
    out = ti.srgb(ti.lin(cloth) * (1 - a) + ti.lin(ink) * a)
    return ti.dither8(out, rng, int(ti.CLIP_SRGB * 255)), off, good


def inferred_back(front, off, good, chroma, rng):
    """Mode 1: plain back from the front's clean cloth statistics only. Outline = mirrored front outline."""
    y0, y1, x0, x1 = ti.largest_clean_rect(good)
    patch = off[y0:y1, x0:x1]
    H, W = ti.CANVAS[1], ti.CANVAS[0]
    small = tuple(int(np.ceil(n / ti.SCALE)) + 8 for n in (H, W))
    tex = ti.phase_noise(patch, small, rng)
    up = cv2.resize(tex, None, fx=ti.SCALE, fy=ti.SCALE, interpolation=cv2.INTER_CUBIC)[:H, :W]
    a = front["alpha_up"][:, ::-1]
    on = a > 0.99
    ramp = (np.arange(W, dtype=np.float32) - W / 2) / W
    up = up - np.median(up[on])
    for _ in range(3):
        e0, e1 = (ti.lr_delta(ti.lstar(0.68 * np.exp(up + q * ramp)), on) for q in (0, 0.05))
        up = up - 0.05 * e0 / (e1 - e0) * ramp
    return ti.dither8(ti.white_from(up - np.median(up[on]), chroma), rng, int(ti.CLIP_SRGB * 255)), a, \
        {"source": "front photo, ink-free rectangle", "rect_photo_xyxy": [int(x0), int(y0), int(x1), int(y1)], "patch_log_std": round(float(patch.std()), 5)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["mode1", "mode2"], required=True)
    ap.add_argument("--front", required=True)
    ap.add_argument("--back")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fail-at", choices=["segment", "delight"], help="raise there (hygiene test)")
    a = ap.parse_args()
    if a.mode == "mode1" and a.back is not None:
        ap.error("mode1 takes the front photo only")
    if a.mode == "mode2" and not a.back:
        ap.error("mode2 needs --back")
    sources = {"front": a.front, **({"back": a.back} if a.mode == "mode2" else {})}
    os.makedirs(a.out, exist_ok=True)
    with staged_job("tee_prep_" + a.mode) as job:
        for side, p in sources.items():
            shutil.copyfile(p, os.path.join(job, side + ".jpg"))
        photo = {side: read_photo(os.path.join(job, side + ".jpg")) for side in sources}
        t = time.time()
        seg = Segmenter()
        load = time.time() - t
        raw = {}
        for i, (side, im) in enumerate(photo.items()):
            raw[side] = seg(im, garment_box(im))
            if i == 0:
                cold = time.time() - BOOT             # process start -> first mask
                if a.fail_at == "segment":
                    raise RuntimeError("forced failure after the first mask")
        warm = []
        for _ in range(3):
            for im in photo.values():
                t = time.time()
                seg(im, garment_box(im))
                warm.append(time.time() - t)
        timing = {"cold_start_sec": round(cold, 3), "warm_infer_sec": round(float(np.median(warm)), 4), "model_load_sec": round(load, 3),
                  "precision": "bf16 autocast", "torch_max_allocated_mib": round(seg.torch.cuda.max_memory_allocated() / 2**20, 1)}
        if os.environ.get("TEE_STATS_JSON"):
            with open(os.environ["TEE_STATS_JSON"], "w") as f:
                json.dump(timing, f)
        del seg
        t = time.time()
        sil = {side: silhouette(photo[side], *raw[side]) for side in photo}
        chroma, rep, meta = None, {}, {}
        for side, s in sil.items():                   # front first: its chroma is the reference for both sides
            cv = ti.Canvas(s["poly"])
            s["alpha_up"] = ti.raster(cv.points(s["poly"]), ti.CANVAS)
            k, label = ti.ink_coverage(s["im8"], s["alpha"]) if side == "front" else (np.zeros(s["alpha"].shape, np.float32), None)
            k_up = ti.upscale_ink(k, cv) * (s["alpha_up"] > 0.5) if side == "front" else np.zeros(ti.CANVAS[::-1], np.float32)
            rng = np.random.default_rng({"front": 11, "back": 12}[side])
            write(f"{a.out}/{side}_cutout_rgba.png", cutout(s, cv, k, k_up), s["alpha_up"])
            if a.fail_at == "delight":
                raise RuntimeError("forced failure before de-lighting")
            _, good = ti.cloth_layer(s["im8"], s["alpha"], k)
            if chroma is None:
                chroma = np.median(ti.lin(s["im8"].astype(np.float32) / 255)[good], 0)
            out, off, good = delit(s, k, k_up, cv, chroma, rng, label)
            write(f"{a.out}/{side}_delit_2k.png", out)
            cv2.imwrite(f"{a.out}/{side}_mask_2k.png", np.uint8(s["alpha_up"] * 255 + 0.5))
            with open(f"{a.out}/{side}_outline.json", "w") as f:
                json.dump({"photo_px": s["poly"].round(3).tolist()}, f)
            L0 = ti.lab(s["im8"].astype(np.float32) / 255)
            rep[side] = {**s["report"], "photo_lr_delta_L": round(ti.lr_delta(L0[..., 0], good), 3), "photo_fabric_lab_median": np.median(L0[good], 0).round(2).tolist(),
                         "canvas": {"scale": ti.SCALE, "translate": cv.t.round(3).tolist(), "size": list(ti.CANVAS)}}
            meta[side] = garment_meta(s["poly"], cv)
            if side == "front":
                cv2.imwrite(f"{a.out}/front_ink_mask_2k.png", np.uint8(k_up * 255 + 0.5))
                np.savez_compressed(f"{a.out}/_diag_ink.npz", k=(k * 255 + 0.5).astype(np.uint8))
                nl = neckline(s["im8"], s["poly"], label)
                meta[side].update(nl["meta"])
                if a.mode == "mode1":
                    back, alpha, info = inferred_back(s, off, good, chroma, np.random.default_rng(13))
                    write(f"{a.out}/mode1_inferred_back_2k.png", back)
                    cv2.imwrite(f"{a.out}/mode1_inferred_back_mask_2k.png", np.uint8(alpha * 255 + 0.5))
                    rep["mode1_back"] = info
    m = {"gate_verdict": None, "mode": a.mode, "model": {"name": "facebook/sam2.1-hiera-large", "license": "Apache-2.0"}, "inputs_read": READ,
         "input_files": {side: os.path.basename(p) for side, p in sources.items()}, "timing": {**timing, "cpu_image_sec": round(time.time() - t, 2)},
         "temp_input_residuals": residuals(), "images": rep, "meta": meta, "loaded_modules": sorted({n.split(".")[0] for n in sys.modules})}
    with open(f"{a.out}/{a.mode}_run.json", "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps({"mode": a.mode, "inputs_read": READ, "residuals": m["temp_input_residuals"], "timing": m["timing"], "images": rep}))


if __name__ == "__main__":
    main()
