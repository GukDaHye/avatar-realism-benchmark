#!/usr/bin/env python3
"""After fit_garment.py: lay the yarn-scale weave normal over the baked panel normal in the .blend, and complete the extra metrics.

  render-python finish_materials.py --blend f.blend --fabric wool_blazer --extra f_extra.json --job merged_job.json

The weave (0.5 mm yarns) is finer than the panel texture, so it stays a tile on FabricUV. glTF allows one normal texture: the web file keeps
the panel normal alone.
"""
import argparse
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "phase1"), os.path.join(HERE, "..")]
import fabric as fb  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--blend", required=True)
ap.add_argument("--fabric", required=True)
ap.add_argument("--extra", required=True)
ap.add_argument("--job", required=True)
a = ap.parse_args()
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
_, _, nrm = fb.weave(a.fabric, fb.FABRICS[a.fabric]["fallback"])
for m in bpy.data.materials:
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
    if not b or not b.inputs["Normal"].links:
        continue
    nt = m.node_tree
    first = b.inputs["Normal"].links[0].from_node
    if first.type != "NORMAL_MAP":
        continue
    N, L = nt.nodes.new, nt.links.new
    t, u, w, g, add, sub, unit = (N(x) for x in ("ShaderNodeTexImage", "ShaderNodeUVMap", "ShaderNodeNormalMap", "ShaderNodeNewGeometry", "ShaderNodeVectorMath", "ShaderNodeVectorMath", "ShaderNodeVectorMath"))
    t.image, u.uv_map, w.uv_map = fb.image(f"{m.name}_weave_normal", nrm, False), fb.FABRIC_UV, fb.FABRIC_UV
    add.operation, sub.operation, unit.operation = "ADD", "SUBTRACT", "NORMALIZE"
    L(u.outputs[0], t.inputs["Vector"]), L(t.outputs["Color"], w.inputs["Color"])
    L(first.outputs[0], add.inputs[0]), L(w.outputs[0], add.inputs[1])
    L(add.outputs[0], sub.inputs[0]), L(g.outputs["Normal"], sub.inputs[1])
    L(sub.outputs[0], unit.inputs[0]), L(unit.outputs[0], b.inputs["Normal"])
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_mainfile(compress=True)
e = json.load(open(a.extra))
e.update(json.load(open(a.job)))
json.dump(e, open(a.extra, "w"))
print("ok")
