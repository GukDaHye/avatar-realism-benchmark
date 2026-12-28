#!/usr/bin/env python3
"""Stage 2a: SAM3 text-prompted masks of the selfie (hair, eyebrows, clothing). GPU, runs in .venv-ai."""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

PROMPTS = {"hair": "hair", "eyebrow": "eyebrow", "clothing": "shirt", "face": "face", "ear": "ear", "person": "person"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="output .npz of soft masks (uint8)")
    a = ap.parse_args()
    hf = os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache")
    path = sorted(glob.glob(f"{hf}/hub/models--jetjodh--sam3/snapshots/*"))[-1]
    torch.cuda.reset_peak_memory_stats()
    model = Sam3Model.from_pretrained(path, dtype=torch.float32).to("cuda").eval()
    proc = Sam3Processor.from_pretrained(path)
    im = Image.open(a.image).convert("RGB")
    out = {}
    for key, text in PROMPTS.items():
        x = proc(images=im, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            y = model(**x)
        r = proc.post_process_instance_segmentation(y, threshold=0.4, mask_threshold=0.5,
                                                    target_sizes=[(im.height, im.width)])[0]
        m = r["masks"].cpu().numpy().astype(bool)
        s = r["scores"].cpu().numpy()
        print(key, "instances", len(m), "scores", s.round(2).tolist(), "area", [int(k.sum()) for k in m])
        out[key] = (m.any(0) if len(m) else np.zeros((im.height, im.width), bool)).astype(np.uint8) * 255
    np.savez_compressed(a.out, **out)
    if os.environ.get("TORCH_VRAM_STATS_JSON"):
        with open(os.environ["TORCH_VRAM_STATS_JSON"], "w") as f:
            json.dump({"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20)}, f)


if __name__ == "__main__":
    main()
