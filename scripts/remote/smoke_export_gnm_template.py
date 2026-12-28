#!/usr/bin/env python3
"""Export the neutral GNM template from the shared HF cache as a GLB with placeholder PBR materials.

  --variant head         GNM Head (default)
  --variant body         GNM Body, one connected mesh
  --variant split_neck   GNM Body cut at the neck, head lifted by --gap-mm and tinted: known-answer
                         test for the /verify neck metrics
Placeholder colours only; this is a harness smoke asset, not an avatar.
"""
import argparse
import glob
import os

import bpy
import numpy as np

# name: base colour (linear), roughness, sheen, coat, coat roughness
MATS = {
    "skin": ((0.50, 0.30, 0.215), 0.52, 0.2, 0.0, 0.0),
    "lips": ((0.40, 0.17, 0.145), 0.36, 0.0, 0.12, 0.2),
    "eye_sclera": ((0.70, 0.66, 0.62), 0.3, 0.0, 0.0, 0.0),
    "eye_iris": ((0.05, 0.022, 0.012), 0.4, 0.0, 0.0, 0.0),
    "eye_pupil": ((0.003, 0.003, 0.003), 0.6, 0.0, 0.0, 0.0),
    "eye_cornea": ((0.70, 0.66, 0.62), 0.04, 0.0, 1.0, 0.02),
    "mouth_interior": ((0.35, 0.10, 0.09), 0.45, 0.0, 0.0, 0.0),
    "teeth": ((0.65, 0.58, 0.47), 0.25, 0.0, 0.3, 0.1),
}


def material(name, spec):
    col, rough, sheen, coat, coat_r = spec
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Sheen Weight"].default_value = sheen
    b.inputs["Sheen Roughness"].default_value = 0.6
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = coat_r
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["head", "body", "split_neck"], default="head")
    ap.add_argument("--gap-mm", type=float, default=3.0)
    a = ap.parse_args()
    cache = os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache")
    npz = "gnm_head.npz" if a.variant == "head" else "gnm_body.npz"
    hits = sorted(glob.glob(f"{cache}/hub/models--google--gnm-v4/snapshots/*/v4_0/{npz}"))
    if not hits:
        raise SystemExit(f"{npz} not in {cache}")
    z = np.load(hits[-1], allow_pickle=False)
    V, Q, UV = z["template_vertex_positions"], z["quads"], z["quad_uvs"]
    G = {n: z["vertex_groups"][i] > 0.5 for i, n in enumerate(z["vertex_group_names"])}
    names = list(MATS)
    face = lambda g: G[g][Q].all(1)
    mat = np.zeros(len(Q), np.int32)
    for g, m in (("mouth_sock", "mouth_interior"), ("tongue", "mouth_interior"), ("gums", "mouth_interior"),
                 ("teeth", "teeth"), ("upper_lip", "lips"), ("lower_lip", "lips"), ("eyes", "eye_sclera"),
                 ("scleras", "eye_sclera"), ("irises", "eye_iris"), ("pupils", "eye_pupil")):
        mat[face(g)] = names.index(m)
    # The exterior is a closed clear shell over the sclera/iris surface.
    mat[face("eye_exteriors")] = names.index("eye_cornea")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if a.variant == "head":  # glTF re-imports sheen as weight 1 x tint, which looks chalky on a placeholder
        MATS["skin"] = (*MATS["skin"][:2], 0.0, 0.0, 0.0)
    mats = {n: material(n, s) for n, s in MATS.items()}
    cornea = next(n for n in mats["eye_cornea"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    cornea.inputs["Transmission Weight"].default_value = 1.0
    cornea.inputs["Base Color"].default_value = (1, 1, 1, 1)
    cornea.inputs["IOR"].default_value = 1.376

    def add(name, sel, lift=0.0, tint=None):
        used, inv = np.unique(Q[sel], return_inverse=True)
        inv = inv.reshape(-1, 4)
        v = V[used] + np.array([0, lift, 0], np.float32)
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).tolist(), [], inv.tolist())
        me.uv_layers.new(name="UVMap").uv.foreach_set("vector", UV[sel].astype(np.float32).ravel())
        for n in names:
            m = mats[n]
            if tint and n == "skin":
                m = material("skin_" + name, (tint, *MATS["skin"][1:]))
            me.materials.append(m)
        me.polygons.foreach_set("material_index", mat[sel])
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)

    if a.variant == "split_neck":
        head = V[Q][:, :, 1].min(1) > 1.43
        add("head", head, lift=a.gap_mm / 1000)
        add("body", ~head, tint=(0.44, 0.27, 0.20))
    else:
        add(f"gnm_{a.variant}", np.ones(len(Q), bool))
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True)
    print(f"exported {a.variant}: {len(V)} verts, {len(Q)} quads -> {out}")


if __name__ == "__main__":
    main()
