#!/usr/bin/env python3
"""Facts about a finished Draco GLB, read from the file and from its decoded copy. numpy + Pillow.

  check_glb.py --glb final.glb --decoded decoded.glb --out facts.json
"""
import argparse
import io
import json
import os
import struct

import numpy as np
from PIL import Image


def load(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def array(g, blob, i):
    a = g["accessors"][i]
    v, t = g["bufferViews"][a["bufferView"]], {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
    k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    o, w = v.get("byteOffset", 0) + a.get("byteOffset", 0), k * np.dtype(t).itemsize
    s = v.get("byteStride", w)
    raw = np.frombuffer(blob, np.uint8)[o:o + s * (a["count"] - 1) + w]
    return np.lib.stride_tricks.as_strided(raw, (a["count"], w), (s, 1)).copy().view(t).reshape(-1, k)


ap = argparse.ArgumentParser()
for k in ("glb", "decoded", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
g, blob = load(a.glb)
d, dblob = load(a.decoded)
V, T, nan, prims = [], [], 0, {}
off = 0
for m in d["meshes"]:
    for p in m["primitives"]:
        at = {k: array(d, dblob, i) for k, i in p["attributes"].items()}
        nan += int(sum((~np.isfinite(x)).sum() for x in at.values()))
        t = array(d, dblob, p["indices"]).reshape(-1, 3).astype(int)
        prims[d["materials"][p["material"]]["name"]] = {"triangles": len(t), "vertices": len(at["POSITION"])}
        V.append(at["POSITION"].astype(float)), T.append(t + off)
        off += len(V[-1])
V, T = np.concatenate(V), np.concatenate(T)
lo, hi = V.min(0), V.max(0)
_, w = np.unique((V / 1e-6).round().astype(np.int64), axis=0, return_inverse=True)      # weld by position: every edge of a closed shell has two faces
W = w.ravel()[T]
W = W[(W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])]
e = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]])
_, c = np.unique(np.sort(e, 1), axis=0, return_counts=True)
_, cd = np.unique(e, axis=0, return_counts=True)
images = []
for i in g["images"]:
    v = g["bufferViews"][i["bufferView"]]
    x = blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
    with Image.open(io.BytesIO(x)) as im:
        images.append({"name": i.get("name"), "size": list(im.size), "mime": i["mimeType"], "bytes": len(x)})
        if i.get("name") == "tee_base_color":
            albedo = np.asarray(im.convert("RGB")).max() / 255
f = [m["pbrMetallicRoughness"].get("baseColorFactor", [0, 0, 0, 1])[:3] for m in g["materials"]]
srgb = lambda x: 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
draco = [("KHR_draco_mesh_compression" in p.get("extensions", {})) for m in g["meshes"] for p in m["primitives"]]
r = {"bytes": os.path.getsize(a.glb), "size_mb": round(os.path.getsize(a.glb) / 1e6, 3), "size_mib": round(os.path.getsize(a.glb) / 2**20, 3),
     "draco_in_extensionsRequired": "KHR_draco_mesh_compression" in g.get("extensionsRequired", []), "draco_primitives": f"{sum(draco)}/{len(draco)}", "extensions_used": g["extensionsUsed"],
     "triangles": int(len(T)), "primitives": prims, "nan_or_inf_values": nan, "bbox_min_m": lo.round(6).tolist(), "bbox_max_m": hi.round(6).tolist(), "bbox_center_m": ((lo + hi) / 2).round(6).tolist(),
     "bbox_size_m": (hi - lo).round(4).tolist(), "node_transforms": [k for n in g["nodes"] for k in ("matrix", "translation", "rotation", "scale") if k in n],
     "open_edges": int((c == 1).sum()), "edges_with_more_than_two_faces": int((c > 2).sum()), "edges_with_inconsistent_winding": int((cd > 1).sum()),
     "images": images, "all_images_embedded": all("bufferView" in i for i in g["images"]), "double_sided_all": all(m.get("doubleSided") for m in g["materials"]),
     "sheen_color_factor": {m["name"]: m["extensions"]["KHR_materials_sheen"]["sheenColorFactor"] for m in g["materials"]},
     "albedo_white_srgb_max": round(float(max(albedo, max(srgb(x) for c in f for x in c))), 4)}
json.dump(r, open(a.out, "w"), indent=1)
print(json.dumps(r))
