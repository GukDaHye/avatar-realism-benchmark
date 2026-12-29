#!/usr/bin/env python3
"""Rank sampled patterns against the front photo with fixed rules (no hand picking).  select_pattern.py <dir> [<dir> ...] --out ranking.json

Valid: decoded and sewn, mesh in one main piece, mesh not torn, sleeves on both sides and a collar when the photo has them, no panels of another garment class.
Score: mean |log ratio| of pattern and photo proportions (flat pattern pieces against the flat garment in the photo). Lower is better.
Unedited patterns always rank before patterns whose skirt panels were removed (drop_panels.py).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_panels as bp  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
meta = json.load(open(f"{bp.SHARED}/garment_meta.json"))
ph = {g: bp.Photo(g, "front", meta) for g in bp.FABRIC}


def photo_facts(p):
    w = lambda t: float(p.lim[int(p.y0 + t * p.H)].sum() / p.H)
    if not p.sleeved:
        return {"waist": w(0.08), "hip": w(0.5), "hem": w(0.95)}
    tip = (p.ty - p.y0) / p.H
    L = 1 - tip  # shoulder tip to hem
    s = p.sleeves[0]
    k = lambda q: float(np.interp(s["s0"] + q * (s["s1"] - s["s0"]), s["g"], s["hi"] - s["lo"]) / p.H / L)
    sh = (p.m["shoulder_tips_px"][1][0] - p.m["shoulder_tips_px"][0][0]) / p.H
    return {"shoulder": sh / L, "chest": w(tip + 0.45 * L) / L, "hem": w(tip + 0.85 * L) / L, "sleeve_length": float((s["s1"] - s["s0"]) / p.H / L), "sleeve_mid_width": k(0.5), "cuff_width": k(0.95)}


def pattern_facts(P):
    kinds = {}
    for p in P:
        kinds.setdefault((p["kind"], p["side"], p["lr"]), []).append(p["P"])
    f = lambda kind, side="front": np.concatenate([q for (k, s, _), v in kinds.items() if k == kind and s == side for q in v])
    trunk = f("torso") if ("torso", "front", "left") in kinds else f("skirt")
    g, lo, hi = bp.edge_profile(trunk[:, 1], trunk[:, 0])
    top, bot = trunk[:, 1].max(), trunk[:, 1].min()
    w = lambda y: float(np.interp(y, g, hi - lo))
    if ("torso", "front", "left") not in kinds:
        wb = np.ptp(f("waistband")[:, 1]) if ("waistband", "front", "") in kinds else 0
        L = top - bot + wb
        y = lambda t: top - (t * L - wb)
        return {"waist": w(min(y(0.08), top - 0.5)) / L, "hip": w(y(0.5)) / L, "hem": w(y(0.95)) / L}
    up = trunk[trunk[:, 1] > top - 0.35 * (top - bot)]
    k = np.argmax(up[:, 1] + 0.8 * np.abs(up[:, 0] - np.median(trunk[:, 0])))
    tip, sh = up[k, 1], 2 * abs(up[k, 0] - (trunk[:, 0].min() + trunk[:, 0].max()) / 2)
    L = tip - bot
    out = {"shoulder": sh / L, "chest": w(tip - 0.45 * L) / L, "hem": w(tip - 0.85 * L) / L}
    if ("sleeve", "front", "left") in kinds:
        q = np.concatenate(kinds["sleeve", "front", "left"])
        c = q.mean(0)
        _, V = np.linalg.eigh(np.cov((q - c).T))
        s, t = (q - c) @ V[:, 2], (q - c) @ V[:, 1]
        s = s * np.sign(V[0, 2])
        cuff = sum(np.ptp((x - c) @ V[:, 2]) for x in kinds.get(("cuff", "front", "left"), []))
        g, lo, hi = bp.edge_profile(s, t)
        T = np.ptp(s) + cuff
        k = lambda u: float(np.interp(s.min() + min(u * T, np.ptp(s) - 1), g, hi - lo) / L)
        out |= {"sleeve_length": T / L, "sleeve_mid_width": k(0.5), "cuff_width": k(0.95)}
    return out


def long_edges(obj):
    v, f = [], []
    for l in open(obj):
        if l.startswith("v "):
            v.append(l.split()[1:4])
        elif l.startswith("f "):
            f.append([x.split("/")[0] for x in l.split()[1:4]])
    v, f = np.array(v, float), np.array(f, int) - 1
    e = np.linalg.norm(v[f] - v[np.roll(f, 1, 1)], axis=2)
    return int((e > 5 * (1 if np.ptp(v[:, 1]) > 10 else 0.01)).sum())


rows = []
for d in a.dirs:
    st = {k: json.load(open(f"{d}/{k}_status.json")) for k in ("boxmesh", "sew") if os.path.isfile(f"{d}/{k}_status.json")}
    for spec in sorted(glob.glob(f"{d}/*/*_specification.json")):
        name = os.path.basename(os.path.dirname(spec))
        g, view, setting, seed = re.match(r"(\w+?)_(front|back)_((?:image_text|image_vocab|image)(?:_body|_worn)?)_s(\d+)", name).groups()
        pan = sorted(json.load(open(spec))["pattern"]["panels"])
        r = {"name": name, "dir": d, "garment": g, "setting": setting, "seed": int(seed), "panels": len(pan)}
        bad = [f"{k}: {v[name]['status']}" for k, v in st.items() if name in v and v[name]["status"] != "ok"]
        kinds = {bp.part_of(x)[0] if not x.startswith("pant") else "trousers" for x in pan}
        if g == "skirt":
            bad += [f"has {k}" for k in kinds - {"skirt", "waistband"}]
        else:
            bad += [f"has {k}" for k in kinds & {"skirt", "waistband", "trousers"}]
            bad += ["sleeves missing"] if len([x for x in pan if re.fullmatch(r"(left|right)_sleeve_[bf]", x)]) != 4 else []
            bad += ["collar missing"] if "collar" not in kinds else []
            bad += ["torso incomplete"] if len([x for x in pan if x.endswith("torso")]) != 4 else []
        stem = spec.replace("_specification.json", "")
        if not bad and os.path.isfile(stem + ".obj") and (e := long_edges(stem + ".obj")) > 20:
            bad.append(f"torn mesh: {e} edges longer than 5 cm")
        if not bad and (lab := next((stem + e for e in ("_gim.npz", "_label.npz") if os.path.isfile(stem + e)), None)):
            P = bp.panels(np.load(lab)["label"], np.load(stem + "_flat.npz")["flat"])
            want, got = photo_facts(ph[g]), pattern_facts(P)
            r["ratios_pattern_over_photo"] = {k: round(float(got[k] / want[k]), 3) for k in want if k in got}
            r["score"] = round(float(np.mean([abs(np.log(x)) for x in r["ratios_pattern_over_photo"].values()])), 4)
            r["collar"] = "collar" in kinds
        e = os.path.join(os.path.dirname(spec), "post_edit.json")
        r["removed_panels"] = json.load(open(e))["removed_panels"] if os.path.isfile(e) else []
        r["rejected"] = bad
        rows.append(r)
rows.sort(key=lambda r: (r["garment"], bool(r["rejected"]), bool(r["removed_panels"]), r.get("score", 9)))
summary = {}
for r in rows:
    s = summary.setdefault(f"{r['garment']}/{r['setting']}" + ("/skirt_removed" if r["removed_panels"] else ""), {"samples": 0, "valid": 0})
    s["samples"] += 1
    s["valid"] += not r["rejected"]
json.dump({"rule": __doc__, "summary": summary, "ranking": rows}, open(a.out, "w"), indent=1)
print(json.dumps(summary))
for r in rows:
    print(r["name"], r.get("score"), "edited" if r["removed_panels"] else "", r["panels"], r.get("collar"), r["rejected"] or r.get("ratios_pattern_over_photo"))
