#!/usr/bin/env python3
"""Import the exported GLBs in Blender, play the clip and compare the deformed vertices with the caches the metrics used (render-python).

  validate_glbs.py --garment c_blazer     writes work/<garment>/glb_check.json
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

FR = (0, 6, 12, 15, 21, 23)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    g = ap.parse_args().garment
    r = {}
    for m, path in (("rwt", f"outputs/phase25/rwt_glbs/track_{g}_rwt.glb"), ("warp", f"outputs/phase25/warp_glbs/track_{g}_warp_preview.glb")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = bpy.context.scene
        s.render.fps = 24
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path), merge_vertices=False)
        ob = max((o for o in bpy.data.objects if o.type == "MESH" and g in o.name), key=lambda o: len(o.data.vertices))
        want = np.load(f"{p25.WORK}/{g}/{m}_web.npy")
        err = {}
        start = min(a.frame_range[0] for a in bpy.data.actions)
        for k in FR:
            s.frame_set(int(round(start)) + k)
            e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            v = np.empty(len(e.data.vertices) * 3, np.float32)
            e.data.vertices.foreach_get("co", v)
            v = v.reshape(-1, 3) @ np.array(e.matrix_world)[:3, :3].T + np.array(e.matrix_world)[:3, 3]
            d = np.linalg.norm(v - want[k], axis=1) if len(v) == want.shape[1] else cKDTree(want[k]).query(v)[0]
            err[f"F{k:02d}"] = round(float(d.max()) * 1000, 4)
        mat = ob.data.materials[0]
        r[m] = dict(vertices=len(v), cache_vertices=want.shape[1], max_error_mm=err, images=len(bpy.data.images), image_nodes=sum(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes), first_action_frame=float(start))
    with open(f"{p25.WORK}/{g}/glb_check.json", "w") as fh:
        json.dump(r, fh, indent=1)
    print(g, json.dumps(r))


if __name__ == "__main__":
    main()
