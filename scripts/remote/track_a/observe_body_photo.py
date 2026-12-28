#!/usr/bin/env python3
"""Stage 1: SAM3 masks and ViTPose COCO-17 keypoints of the full-body photo. GPU, .venv-ai."""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Sam3Model, Sam3Processor, VitPoseForPoseEstimation, VitPoseImageProcessor

PROMPTS = {"person": "person", "hair": "hair", "shirt": "shirt", "leggings": "black leggings", "shoes": "shoe",
           "arms": "arm", "hands": "hand", "face": "face"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    hub = os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache") + "/hub/models--"
    snap = lambda n: sorted(glob.glob(f"{hub}{n}/snapshots/*"))[-1]
    os.makedirs(a.out_dir, exist_ok=True)
    im = Image.open(a.image).convert("RGB")
    out, scores = {}, {}
    model = Sam3Model.from_pretrained(snap("jetjodh--sam3"), dtype=torch.float32).to("cuda").eval()
    proc = Sam3Processor.from_pretrained(snap("jetjodh--sam3"))
    for key, text in PROMPTS.items():
        x = proc(images=im, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            y = model(**x)
        r = proc.post_process_instance_segmentation(y, threshold=0.4, mask_threshold=0.5,
                                                    target_sizes=[(im.height, im.width)])[0]
        m = r["masks"].cpu().numpy().astype(bool)
        scores[key] = [round(float(s), 3) for s in r["scores"]]
        out[key] = m.any(0) if len(m) else np.zeros((im.height, im.width), bool)
        print(key, scores[key], int(out[key].sum()))
    del model
    ys, xs = np.where(out["person"])
    box = [[float(xs.min()), float(ys.min()), float(np.ptp(xs)), float(np.ptp(ys))]]
    pose = VitPoseForPoseEstimation.from_pretrained(snap("usyd-community--vitpose-base-simple")).to("cuda").eval()
    pp = VitPoseImageProcessor.from_pretrained(snap("usyd-community--vitpose-base-simple"))
    x = pp(im, boxes=[box], return_tensors="pt").to("cuda")
    with torch.no_grad():
        k = pp.post_process_pose_estimation(pose(**x), boxes=[box])[0][0]
    names = [pose.config.id2label[i] for i in range(17)]
    kp = {n: [round(float(v), 2) for v in p] + [round(float(s), 3)] for n, p, s in zip(names, k["keypoints"], k["scores"])}
    np.savez_compressed(f"{a.out_dir}/body_masks.npz", **out)
    with open(f"{a.out_dir}/body_observations.json", "w") as f:
        json.dump({"image_size": im.size, "keypoints_xy_score": kp, "mask_scores": scores,
                   "models": ["sam3", "vitpose-base-simple"]}, f, indent=1)
    v = np.asarray(im).astype(float)
    for key, c in (("shirt", (255, 80, 80)), ("leggings", (80, 120, 255)), ("arms", (80, 255, 80)),
                   ("shoes", (255, 255, 0)), ("hair", (255, 0, 255))):
        v[out[key]] = v[out[key]] * 0.55 + np.array(c) * 0.45
    vis = Image.fromarray(v.astype(np.uint8))
    d = ImageDraw.Draw(vis)
    for n, (px, py, s) in kp.items():
        d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 255, 255), outline=(0, 0, 0))
    vis.save(f"{a.out_dir}/body_observations.png")
    print(json.dumps(kp))
    if os.environ.get("TORCH_VRAM_STATS_JSON"):
        with open(os.environ["TORCH_VRAM_STATS_JSON"], "w") as f:
            json.dump({"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20)}, f)


if __name__ == "__main__":
    main()
