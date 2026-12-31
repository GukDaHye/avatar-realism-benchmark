#!/usr/bin/env python3
"""What is really inside the shipped GLBs: materials, texture transforms, texture values. warp-python (numpy, Pillow), CPU.   facts.py a.glb ... -> facts.json on stdout"""
import hashlib
import io
import json
import struct
import sys

import numpy as np
from PIL import Image


def images(j, blob):
    out = []
    for i in j.get("images", []):
        v = j["bufferViews"][i["bufferView"]]
        b = blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
        im = Image.open(io.BytesIO(b))
        out.append(dict(name=i.get("name"), mime=i["mimeType"], px=list(im.size), bytes=len(b), a=np.asarray(im.convert("RGB"))))
    return out


def border(a):
    """Step across the border of the repeating tile, over the median step between neighbouring pixel columns (rows) inside it."""
    a = a.astype(float)
    r = []
    for x in (a, a.swapaxes(0, 1)):
        inside = np.abs(np.diff(x, axis=1)).mean((0, 2))
        r.append(round(float(np.abs(x[:, 0] - x[:, -1]).mean() / np.quantile(inside, 0.9)), 3))
    return r


def one(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j, blob = json.loads(b[20:20 + n]), b[28 + n:]
    im = images(j, blob)
    src = lambda t: im[j["textures"][t["index"]]["source"]]
    mats = []
    for m in j["materials"]:
        p, e = m["pbrMetallicRoughness"], m.get("extensions", {})
        tr = lambda t: None if t is None else dict(texture=src(t)["name"], px=src(t)["px"], mime=src(t)["mime"], repeat=t.get("extensions", {}).get("KHR_texture_transform", {}).get("scale", [1, 1]), texCoord=t.get("texCoord", 0), **({"scale": t["scale"]} if "scale" in t else {}), **({"strength": t["strength"]} if "strength" in t else {}))
        mr = p.get("metallicRoughnessTexture")
        f = p.get("roughnessFactor", 1)
        rough = [round(float(q) / 255 * f, 3) for q in np.percentile(src(mr)["a"][..., 1], [0, 50, 100])] if mr else [f] * 3
        mats.append(dict(name=m["name"], baseColorTexture=tr(p.get("baseColorTexture")), baseColorFactor=[round(x, 4) for x in p.get("baseColorFactor", [1, 1, 1, 1])], metallicFactor=p.get("metallicFactor", 1), roughness_min_median_max=rough, normalTexture=tr(m.get("normalTexture")), metallicRoughnessTexture=tr(mr), occlusionTexture=tr(m.get("occlusionTexture")),
                         sheenColorFactor=e.get("KHR_materials_sheen", {}).get("sheenColorFactor"), sheenRoughnessFactor=e.get("KHR_materials_sheen", {}).get("sheenRoughnessFactor")))
    white = [i for i in im if i["name"] in ("tee_base_color", "ml_top_base")]
    tiles = {i["name"]: border(i["a"]) for i in im if i["px"] == [512, 512] and i["name"].split("_")[-1] in ("normal", "mr")}
    P = [p for m in j["meshes"] for p in m["primitives"]]
    return dict(size_bytes=len(b), size_mb=round(len(b) / 1e6, 3), sha256=hashlib.sha256(b).hexdigest(), extensionsUsed=j.get("extensionsUsed"), extensionsRequired=j.get("extensionsRequired"), draco_primitives=f"{sum('KHR_draco_mesh_compression' in p.get('extensions', {}) for p in P)}/{len(P)}",
                albedo_white_srgb_max=round(max(float(i["a"].max()) for i in white) / 255, 4) if white else None, tile_border_step_over_p90_inner_step=tiles, images=[{k: v for k, v in i.items() if k != "a"} for i in im], materials=mats)


print(json.dumps({f.split("/")[-1]: one(f) for f in sys.argv[1:]}))
