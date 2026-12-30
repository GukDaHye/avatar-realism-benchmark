#!/usr/bin/env python3
"""Facts of the packaged GLBs, read from the decoded files, and occlusion_masks.json for the packaged names. CPU only, envs/warp python.

  measure_package.py --glb <arch A folder> --combined f.glb --out <dir>     -> occlusion_masks.json, files.json
"""
import argparse
import io
import json
import os
import subprocess
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "remote")
sys.path[:0] = [os.path.join(R, "phase3"), R]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import glb as gl  # noqa: E402

GB = ml_guard.GB
NAMES = {"top": "top.glb", "top_untucked": "top_untucked.glb", "bottom": "bottom.glb", "jacket": "jacket.glb"}


def decoded(path):
    f = f"{GB}/tmp/pack_{os.getpid()}.glb"
    subprocess.run([f"{GB}/tools/bin/draco-glb", "decode", path, f], check=True, stdout=subprocess.DEVNULL)
    try:
        return gl.Glb(f)
    finally:
        os.remove(f)


def facts(path):
    raw, g = gl.Glb(path).j, decoded(path)
    P, C, bad, white, tri = [], [], 0, {}, {}
    for me in g.j["meshes"]:
        for p in me["primitives"]:
            a = {k: g.read(i) for k, i in p["attributes"].items()}
            bad += sum(int((~np.isfinite(x)).sum()) for x in a.values() if x.dtype.kind == "f")
            t = g.read(p["indices"]).reshape(-1, 3).astype(int)
            P.append(a["POSITION"][np.unique(t)]), C.append(a["POSITION"][t].mean(1))
            tri[me.get("name", "")] = tri.get(me.get("name", ""), 0) + len(t)
    P, C, px = np.concatenate(P), np.concatenate(C), {}
    for i, im in enumerate(g.j.get("images", [])):
        b = g.j["bufferViews"][im["bufferView"]]
        with Image.open(io.BytesIO(bytes(g.blob[b.get("byteOffset", 0):b.get("byteOffset", 0) + b["byteLength"]]))) as pic:
            px[im.get("name", str(i))] = list(pic.size)
            if "base" in im.get("name", ""):
                white[im["name"]] = round(np.asarray(pic.convert("RGB")).max() / 255, 4)
    prims = [p for me in raw["meshes"] for p in me["primitives"]]
    out = dict(size_bytes=os.path.getsize(path), size_mb=round(os.path.getsize(path) / 1e6, 3), draco_compressed=all("KHR_draco_mesh_compression" in p.get("extensions", {}) for p in prims),
               triangles=len(C), triangles_by_mesh=tri, vertices=len(P), nan_or_inf_values=bad, bbox_center_m=((P.min(0) + P.max(0)) / 2).round(6).tolist(), bbox_size_m=(P.max(0) - P.min(0)).round(4).tolist(),
               double_sided=all(m.get("doubleSided") for m in raw["materials"]), materials=len(raw["materials"]), images_px=px, all_images_embedded=all("bufferView" in i for i in raw.get("images", [])),
               base_color_srgb_max=white, animations=len(raw.get("animations", [])), extensions_used=raw.get("extensionsUsed", []), nodes=[n.get("name") for n in raw["nodes"]][:8])
    return out, C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("glb", "combined", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    old = json.load(open(f"{a.glb}/arch_a_occlusion_masks.json"))
    files, layers = {}, {}
    for n, f in NAMES.items():
        files[f], C = facts(f"{a.glb}/arch_a_{n}.glb")
        L = dict(old["layers"].get(n) or dict(web_triangle_count=len(C), web_probes=[[int(i), C[i].round(6).tolist()] for i in np.linspace(0, len(C) - 1, 12).astype(int)], hidden_by={}))
        assert L["web_triangle_count"] == len(C) and all(np.linalg.norm(C[i] - p) < 1e-3 for i, p in L["web_probes"]), n
        files[f]["mask_probes_matched"] = len(L["web_probes"])
        files[f]["hidden_triangles_by"] = {by: sum(k for _, k in h["web_triangle_ranges"]) for by, h in L["hidden_by"].items()}
        layers[n] = {"file": f, **{k: v for k, v in L.items() if k != "hidden_by"}, "hidden_by": {by: {k: v for k, v in h.items() if k != "blend_face_attribute"} for by, h in L["hidden_by"].items()}}
    files["body.glb"], _ = facts(f"{a.glb}/body.glb")
    c, C = facts(a.combined)
    c["assembly"] = json.load(open(f"{a.out}/combine.json"))
    c["bbox_center_offset_mm"] = round(1000 * float(np.linalg.norm(c["bbox_center_m"])), 4)
    files["outfit_3layer_combined.glb"] = c
    note = "Triangle numbers count the DECODED file: mesh index, then primitive index, then index buffer. A viewer must compare web_triangle_count and the probe centroids before hiding anything. hidden_by: apply a list only while that garment is worn; keys are layer names of this file."
    json.dump({**{k: v for k, v in old.items() if k != "layers"}, "numbering": note, "layers": layers}, open(f"{a.out}/occlusion_masks.json", "w"), separators=(",", ":"))
    json.dump(files, open(f"{a.out}/files.json", "w"), indent=1)
    print(json.dumps(files, indent=None))


if __name__ == "__main__":
    main()
