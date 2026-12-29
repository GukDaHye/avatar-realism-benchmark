#!/usr/bin/env python3
"""24-frame strips for a quick look at the motion: strip.py --out DIR [--az 30] [--name body] [--garment X.blend --cache Y.npy]"""
import argparse
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
GB = "/home/higgs/garment-bench"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="body")
    ap.add_argument("--garment")
    ap.add_argument("--cache")
    ap.add_argument("--az", type=float, default=30)
    ap.add_argument("--span", type=float, default=1.8)
    ap.add_argument("--target", type=float, nargs=3, default=[0, 0, 0.83])
    ap.add_argument("--frames", default=",".join(map(str, range(24))))
    ap.add_argument("--px", type=int, default=440)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    fr = [int(x) for x in a.frames.split(",")]
    d = os.path.join(a.out, f"_{a.name}")
    os.makedirs(d, exist_ok=True)
    shots = [dict(garment=a.garment and os.path.abspath(a.garment), cache=a.cache and os.path.abspath(a.cache), frame=k, az=a.az, target=a.target, span=a.span,
                  size=[a.px, a.px], out=f"{d}/f{k:02d}.png") for k in fr]
    jobs = f"{d}/jobs.json"
    with open(jobs, "w") as f:
        json.dump(dict(body=os.path.abspath("outputs/phase25/work/body_motion_24f.npz"), hdri=f"{GB}/worktrees/garment-phase25/tmp/neutral_studio.exr",
                       samples=a.samples, shots=shots), f)
    r = subprocess.run([sys.executable, f"{HERE}/render_frames.py", "--jobs", jobs], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout[-1500:] + r.stderr[-3000:])
    rows = -(-len(fr) // a.cols)
    im = Image.new("RGB", (a.cols * a.px, rows * a.px))
    for i, s in enumerate(shots):
        t = Image.open(s["out"]).convert("RGB")
        ImageDraw.Draw(t).text((8, 6), f"F{s['frame']:02d}", fill=(255, 255, 255))
        im.paste(t, (i % a.cols * a.px, i // a.cols * a.px))
    im.save(f"{a.out}/{a.name}.jpg", quality=88)
    print(f"{a.out}/{a.name}.jpg")


if __name__ == "__main__":
    main()
