#!/usr/bin/env python3
"""Job lists for infer_swifttailor.py:  make_jobs.py <out.json> --settings image,image_text,image_vocab --seeds 0,1 [--garments ..] [--view front]"""
import argparse
import json

# Short category hints: what a user would type, nothing taken from the photo by hand beyond the garment class.
HINT = {"blazer": "a long-sleeve blazer jacket with lapel collar", "skirt": "a pencil skirt with waistband", "shirt": "a long-sleeve button-down shirt with collar and cuffs"}
# The same facts in the words of the training captions (GCD-MM). In 6,000 sampled captions "blazer", "jacket" and "pencil" never occur, "shirt" once.
VOCAB = {"blazer": "The upper garment features long sleeves and lapels with a deep V-neckline. The silhouette is straight and the hem is even.",
         "skirt": "The skirt is knee-length with a fitted silhouette and a narrow waistband.",
         "shirt": "The upper garment features long sleeves with cuffs and a collar. The silhouette is straight and the hem is even."}
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("out")
ap.add_argument("--settings", default="image,image_text")
ap.add_argument("--seeds", default="0")
ap.add_argument("--garments", default="blazer,skirt,shirt")
ap.add_argument("--view", default="front")
ap.add_argument("--frame", choices=["fill", "body", "worn"], default="fill")
a = ap.parse_args()
jobs = [{"name": f"{g}_{a.view}_{s}{'' if a.frame == 'fill' else '_' + a.frame}_s{k}", "garment": g, "view": a.view, "frame": a.frame, "text": {"image_text": HINT, "image_vocab": VOCAB}.get(s, {}).get(g), "seed": int(k)}
        for s in a.settings.split(",") for g in a.garments.split(",") for k in a.seeds.split(",")]
json.dump(jobs, open(a.out, "w"), indent=1)
print(len(jobs), "jobs")
