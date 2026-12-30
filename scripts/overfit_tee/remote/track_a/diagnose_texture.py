#!/usr/bin/env python3
"""Is the garbled lettering a fault of this installation or of the model? Same process, seed and settings on several inputs. Never product input.
  diagnose_texture.py --front front_cutout_rgba.png --out <dir>"""
import argparse
import json
import os

import run_trellis2_tee as rt  # first: installs the stubs and the back-photo guard
import cv2
import numpy as np
import torch
from PIL import Image

import panels as pn

ap = argparse.ArgumentParser()
ap.add_argument("--front", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--marks", action="store_true", help="simple prints on the plain tee instead: does the print land where the picture has it?")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ex = f"{rt.GB}/worktrees/track_a/vendor/TRELLIS.2/assets/example_image"
pick = sorted(f for f in os.listdir(ex) if f.endswith((".webp", ".png")))[:40]
with rt.hygiene.staged_job("track_a_diag") as job:
    tee = rt.square(a.front)
    up = tee.resize((1024, 1024), Image.Resampling.LANCZOS)
    grey = Image.fromarray((np.asarray(tee).astype(float) * 0.80).astype(np.uint8))
    cases = {"tee_official": (tee, {}), "tee_1024px": (up, {}), "tee_80pct_grey": (grey, {}), "tee_tex_guidance3": (tee, {"tex_slat_sampler_params": {"guidance_strength": 3.0}})}
    n = 0
    for f in pick:
        im = Image.open(f"{ex}/{f}")
        if im.mode == "RGBA" and np.asarray(im)[..., 3].min() < 10:
            im.save(f"{job}/x.png")
            cases[f"example_{f[:8]}"] = (rt.square(f"{job}/x.png"), {})
            n += 1
            if n == 2:
                break
    if a.marks:
        px = np.asarray(tee).copy()
        body = px.max(2) > 40
        sil = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
        px[sil] = np.median(px[body], 0)  # same outline, no print
        h, w = px.shape[:2]
        def draw(fn):
            q = px.copy()
            fn(q)
            q[~sil] = 0
            return Image.fromarray(q)
        P = lambda x, y: (int(x * w), int(y * h))
        cases = {"bar": (draw(lambda q: cv2.line(q, P(0.28, 0.80), P(0.70, 0.22), (15, 15, 15), int(0.06 * w))), {}),
                 "red_square_left": (draw(lambda q: cv2.rectangle(q, P(0.28, 0.35), P(0.45, 0.52), (190, 20, 20), -1)), {}),
                 "block_letters": (draw(lambda q: cv2.putText(q, "SLEEP", P(0.24, 0.55), cv2.FONT_HERSHEY_SIMPLEX, 0.0053 * w, (15, 15, 15), int(0.03 * w))), {})}
    pipe = rt.load(False)
    rep, rows = {"tex_params": pipe.tex_slat_sampler_params}, []
    for k, (im, extra) in cases.items():
        m, _ = pipe.run(im, seed=42, preprocess_image=False, pipeline_type="1024_cascade", return_latent=True, **extra)
        m = m[0]
        p = f"{job}/m.pt"
        torch.save({"v": m.vertices, "f": m.faces, "voxel_size": m.voxel_size, "coords": m.coords.short(), "attrs": (m.attrs.clamp(0, 1) * 255).round().byte(), "shape": list(m.voxel_shape)}, p)
        V = pn.views(*pn.load(p))
        r = [np.asarray(im.resize((500, 500))).astype(np.float32) / 255] + [cv2.resize(np.where(V[s]["on"][..., None], V[s]["col"][..., :3], 0.25).astype(np.float32), (500, 500), interpolation=cv2.INTER_AREA) for s in ("front", "back")]
        rows.append(np.concatenate(r, 0))
        rep[k] = {"input_px": list(im.size), "faces": len(m.faces)}
        print(k, rep[k], flush=True)
        del m, V
        torch.cuda.empty_cache()
Image.fromarray((np.clip(np.concatenate(rows, 1), 0, 1) * 255).astype(np.uint8)).save(f"{a.out}/diagnose{'_marks' * a.marks}.png")
json.dump(rep, open(f"{a.out}/diagnose{'_marks' * a.marks}.json", "w"), indent=1)
print("DIAG_DONE")
