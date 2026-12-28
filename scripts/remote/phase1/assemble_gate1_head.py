#!/usr/bin/env python3
"""Stage 4: assemble gnm_head_gate1.blend (+ geometry .glb). Headless bpy, CPU only."""
import argparse
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RADIUS = (1.0, 0.35, 0.20)
MICRO_REPEAT, MICRO_STRENGTH = 22.0, 0.30


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    tex = f"{d}/textures"
    import glob
    hf = os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache")
    z = np.load(sorted(glob.glob(f"{hf}/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_head.npz"))[-1])
    Q, UV = z["quads"], z["quad_uvs"]
    G = {n: z["vertex_groups"][i] > 0.5 for i, n in enumerate(z["vertex_group_names"])}
    V = np.load(f"{d}/gnm_head_params.npz")["unposed_expression_verts"]
    # The fitted lips part by a fraction of a millimetre; the selfie shows them closed. Meet in the middle.
    V = V.copy()
    up, lo = V[G["upper_lip"]], V[G["lower_lip"]]
    half = 0.9 * np.abs(up[:, 0]).max()
    xs = np.linspace(-half, half, 41)
    near = lambda p, x: p[np.abs(p[:, 0] - x) < 0.003]
    yu = np.array([near(up, x)[:, 1].min() for x in xs])
    yl = np.array([near(lo, x)[:, 1].max() for x in xs])
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    sm = lambda v: np.convolve(np.pad(v, 6, mode="edge"), k / k.sum(), "valid")
    gap = sm(np.clip(yu - yl + 0.0016, 0, 0.0025)) * np.clip((half - np.abs(xs)) / 0.005, 0, 1)
    soft = ~(G["teeth"] | G["gums"] | G["tongue"] | G["eyes"])
    dy = V[:, 1] - np.interp(V[:, 0], xs, sm((yu + yl) / 2))
    move = 0.5 * np.interp(V[:, 0], xs, gap, 0, 0) * np.exp(-(dy / 0.006) ** 2) * (V[:, 2] > lo[:, 2].min() - 0.012)
    V[:, 1] -= np.where(soft, np.sign(dy) * move, 0)
    print(f"lip gap closed: max {gap.max() * 1000:.2f} mm, max vertex shift {np.abs(move[soft]).max() * 1000:.2f} mm")
    bpy.ops.wm.read_factory_settings(use_empty=True)

    images = {}

    def img(name, data):
        if name not in images:
            im = bpy.data.images.load(f"{tex}/{name}.png")
            im.colorspace_settings.name = "Non-Color" if data else "sRGB"
            images[name] = im
        return images[name]

    def new(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        b, o = t.nodes.new("ShaderNodeBsdfPrincipled"), t.nodes.new("ShaderNodeOutputMaterial")
        t.links.new(b.outputs[0], o.inputs["Surface"])
        return m, t, b

    def setv(b, **kw):
        for k, v in kw.items():
            b.inputs[k.replace("_", " ")].default_value = v

    def teximg(t, name, data, vec=None):
        n = t.nodes.new("ShaderNodeTexImage")
        n.image, n.name, n.label = img(name, data), name, name
        if vec:
            t.links.new(vec, n.inputs["Vector"])
        return n.outputs["Color"]

    def dual_normal(t, b, strength):
        """N = normalize(N_macro + weight * (N_micro - N_geometry)): detail slopes add up, neither map is overwritten.

        The micro Normal Map node carries the strength, so /verify can switch off only the micro layer.
        """
        uv = t.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        mp = t.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (MICRO_REPEAT,) * 3
        t.links.new(uv.outputs[0], mp.inputs["Vector"])

        def nmap(name, colour, k):
            n = t.nodes.new("ShaderNodeNormalMap")
            n.name = n.label = name
            n.uv_map = "UVMap"
            n.inputs["Strength"].default_value = k
            t.links.new(colour, n.inputs["Color"])
            return n.outputs[0]

        def vmath(op, x, y=None):
            n = t.nodes.new("ShaderNodeVectorMath")
            n.operation = op
            t.links.new(x, n.inputs[0])
            if y is not None:
                t.links.new(y, n.inputs[1])
            return n
        macro = nmap("macro_normal", teximg(t, "macro_normal", True, uv.outputs[0]), 1.0)
        micro = nmap("micro_normal", teximg(t, "micro_normal_tile", True, mp.outputs[0]), strength)
        geo = t.nodes.new("ShaderNodeNewGeometry")
        delta = vmath("SUBTRACT", micro, geo.outputs["Normal"])
        fade = vmath("SCALE", delta.outputs[0])
        t.links.new(teximg(t, "micro_normal_weight", True, uv.outputs[0]), fade.inputs["Scale"])
        total = vmath("ADD", macro, fade.outputs[0])
        t.links.new(vmath("NORMALIZE", total.outputs[0]).outputs[0], b.inputs["Normal"])

    def skin(name, lip=False):
        m, t, b = new(name)
        t.links.new(teximg(t, "composite_albedo", False), b.inputs["Base Color"])
        b.subsurface_method = "RANDOM_WALK_SKIN"
        setv(b, Subsurface_Radius=RADIUS, IOR=1.40, Subsurface_Scale=0.008 if lip else 0.010)
        if lip:
            setv(b, Subsurface_Weight=0.42, Roughness=0.36, Coat_Weight=0.12, Coat_Roughness=0.25)
        else:
            t.links.new(teximg(t, "sss_weight_map", True), b.inputs["Subsurface Weight"])
            t.links.new(teximg(t, "roughness_map", True), b.inputs["Roughness"])
            setv(b, Sheen_Weight=0.20, Sheen_Roughness=0.62, Sheen_Tint=(0.95, 0.85, 0.78, 1.0))
        t.links.new(teximg(t, "specular_map", True), b.inputs["Specular IOR Level"])
        dual_normal(t, b, MICRO_STRENGTH)
        return m

    mats = {"facial_skin": skin("facial_skin"), "scalp_bald": skin("scalp_bald"), "lips": skin("lips", lip=True)}
    for name, im in (("eye_sclera", "eye_sclera_albedo"), ("eye_iris", "eye_iris_albedo")):
        m, t, b = new(name)
        t.links.new(teximg(t, im, False), b.inputs["Base Color"])
        if name == "eye_sclera":
            setv(b, Roughness=0.16, Subsurface_Weight=0.26, Subsurface_Scale=0.004, Subsurface_Radius=RADIUS,
                 Coat_Weight=0.50, Coat_Roughness=0.05)
        else:
            setv(b, Roughness=0.35, Specular_IOR_Level=0.0)  # immersed in aqueous humour: no air interface
        mats[name] = m
    m, t, b = new("eye_cornea")
    setv(b, Base_Color=(1, 1, 1, 1), Transmission_Weight=1.0, Roughness=0.03, IOR=1.376, Specular_IOR_Level=0.65,
         Coat_Weight=0.95, Coat_Roughness=0.02, Coat_IOR=1.2)  # tear film: default 1.5 hides the iris behind glare
    # Without caustics a glass shell shadows the eyeball; let light through on shadow and diffuse rays.
    lp, mx = t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMath")
    clear, mix = t.nodes.new("ShaderNodeBsdfTransparent"), t.nodes.new("ShaderNodeMixShader")
    mx.operation = "MAXIMUM"
    t.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
    t.links.new(lp.outputs["Is Diffuse Ray"], mx.inputs[1])
    t.links.new(mx.outputs[0], mix.inputs[0])
    t.links.new(b.outputs[0], mix.inputs[1])
    t.links.new(clear.outputs[0], mix.inputs[2])
    t.links.new(mix.outputs[0], next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    mats["eye_cornea"] = m
    m, t, b = new("mouth_interior")
    setv(b, Base_Color=(0.32, 0.09, 0.08, 1), Roughness=0.4)
    mats["mouth_interior"] = m
    m, t, b = new("teeth")
    setv(b, Base_Color=(0.62, 0.55, 0.44, 1), Roughness=0.25)
    mats["teeth"] = m

    names = list(mats)
    face = lambda g: G[g][Q].all(1)
    fc = V[Q].mean(1)
    fore = V[G["forehead_region"]].mean(0)
    mat = np.zeros(len(Q), np.int32)
    mat[fc[:, 1] + 0.35 * (0.090 - fc[:, 2]) > fore[1] + 0.036] = names.index("scalp_bald")
    for g, n in (("mouth_sock", "mouth_interior"), ("tongue", "mouth_interior"), ("gums", "mouth_interior"),
                 ("teeth", "teeth"), ("upper_lip", "lips"), ("lower_lip", "lips"), ("eyes", "eye_sclera"),
                 ("scleras", "eye_sclera"), ("irises", "eye_iris"), ("eye_exteriors", "eye_cornea")):
        mat[face(g)] = names.index(n)
    me = bpy.data.meshes.new("gnm_head")
    me.from_pydata(np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1).tolist(), [], Q.tolist())
    me.uv_layers.new(name="UVMap").uv.foreach_set("vector", UV.astype(np.float32).ravel())
    for n in names:
        me.materials.append(mats[n])
    me.polygons.foreach_set("material_index", mat)
    me.polygons.foreach_set("use_smooth", np.ones(len(Q), bool))
    ob = bpy.data.objects.new("gnm_head", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    # Smooth silhouette at render time only; the mesh itself stays the 17,821-vertex GNM topology.
    sub = ob.modifiers.new("render_smooth", "SUBSURF")
    sub.levels, sub.render_levels = 0, 1
    bpy.context.view_layer.update()
    print({n: int((mat == i).sum()) for i, n in enumerate(names)})

    blend = f"{d}/gnm_head_gate1.blend"
    for im in bpy.data.images:
        if im.source == "FILE":
            im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)
    ob.modifiers.clear()
    # Geometry-only GLB (materials without images: glTF cannot carry the skin shading).
    for m in mats.values():
        for n in [n for n in m.node_tree.nodes if n.type in ("TEX_IMAGE", "NORMAL_MAP")]:
            m.node_tree.nodes.remove(n)
    bpy.ops.export_scene.gltf(filepath=f"{d}/gnm_head_gate1.glb", export_format="GLB", export_yup=True)
    print("saved", blend, os.path.getsize(blend) // 2**20, "MiB")


if __name__ == "__main__":
    main()
