#!/usr/bin/env python3
"""Pose an MHR body canonically and mount the frozen Gate 1 head on it. CPU only, two environments.

  --stage pose     (.venv-sam3d, torch) re-evaluates the MHR model with the predicted shape and bone lengths and
                   a canonical A-pose. Nothing is bent afterwards, so clothing-independent shape and pose stay apart.
  --stage stitch   (Blender Python, bpy) collar cut, welded neck, body skin, .blend / .glb export.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trackb_geometry as g  # noqa: E402

GATE1 = "/home/higgs-ai/projects/avatar-realism-benchmark/outputs/gate1"
ABDUCTION = 38.0


def load_mhr(path):
    """TorchScript MHR on the CPU. Returns fn(shape, params) -> (verts, joints) in the Blender frame, and the rig."""
    import torch
    m = torch.jit.load(path, map_location="cpu")
    t = dict(m.named_buffers())
    t.update(dict(m.named_parameters()))
    get = lambda k: t["character_torch." + k].detach().numpy()
    parents = get("skeleton.joint_parents")
    n = len(get("mesh.rest_vertices"))
    vi, ji, wi = (get("linear_blend_skinning." + k) for k in
                  ("vert_indices_flattened", "skin_indices_flattened", "skin_weights_flattened"))
    arm = np.zeros(len(parents), bool)
    for k in range(len(parents)):
        q = k
        while q >= 0 and not arm[k]:
            arm[k] = q in (g.J["l_shoulder"], g.J["r_shoulder"])
            q = parents[q]
    weight = np.bincount(vi.astype(int), wi * arm[ji.astype(int)], minlength=n)
    rig = {"faces": get("mesh.faces").astype(np.int64), "uv": get("mesh.texcoords"),
           "uv_faces": get("mesh.texcoord_faces").astype(np.int64), "arm_mask": weight > 0.5}

    def run(shape, params, skeleton_only=False):
        if skeleton_only:  # same joints as the full model, 40 times faster
            q = torch.cat([torch.tensor(np.reshape(params, (1, g.N_PARAMS)), dtype=torch.float32), torch.zeros(1, 45)], 1)
            c = m.character_torch
            with torch.no_grad():
                s = c.joint_parameters_to_skeleton_state(c.model_parameters_to_joint_parameters(q))
            return None, g.mhr_to_blender(s[0, :, :3].numpy() / 100)
        with torch.no_grad():
            v, s = m(torch.tensor(np.reshape(shape, (1, 45)), dtype=torch.float32),
                     torch.tensor(np.reshape(params, (1, g.N_PARAMS)), dtype=torch.float32), torch.zeros(1, 72))
        return g.mhr_to_blender(v[0].numpy() / 100), g.mhr_to_blender(s[0, :, :3].numpy() / 100)
    return run, rig


def pose_body(run, shape, predicted_params, abduction=ABDUCTION):
    params = g.canonical_pose_params(predicted_params)
    params = g.solve_apose_params(params, lambda q: run(shape, q, True)[1], abduction)
    verts, joints = g.ground_and_centre(*run(shape, params))
    return params, verts.astype(np.float64), joints.astype(np.float64)


def stage_pose(a):
    with open(os.path.join(a.raw, "inference.json")) as f:
        info = json.load(f)
    r = np.load(os.path.join(a.raw, "mhr_result.npz"))
    run, rig = load_mhr(info["mhr_model_path"])
    # The rig must reproduce the network's own mesh before it is trusted with another pose.
    shape, pred = np.ravel(r["shape_params"]), np.ravel(r["mhr_model_params"])
    own = g.mhr_to_blender(r["pred_vertices"] * [1, -1, -1])
    err = float(np.abs(run(shape, pred)[0] - own).max() * 1000)
    if err > 1.0:
        raise SystemExit(f"MHR re-evaluation differs from the network output by {err:.2f} mm")
    if not np.array_equal(rig["faces"], r["faces"]):
        raise SystemExit("MHR topology differs from the network's faces")
    params, verts, joints = pose_body(run, shape, pred)
    np.savez_compressed(a.apose, verts=verts, joints=joints, params=params, shape=shape, **rig)
    m = {"reevaluation_error_mm": round(err, 4), "target_abduction_deg": ABDUCTION, **g.apose_metrics(verts, joints)}
    with open(os.path.splitext(a.apose)[0] + ".json", "w") as f:
        json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2))


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage_stitch(a):
    import bpy
    import trackb_skin as skin
    t0 = time.time()
    blend = os.path.join(a.gate1, "gnm_head_gate1.blend")
    before = file_hash(blend)
    body = np.load(a.apose)
    bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False, use_scripts=False)
    ob = bpy.data.objects["gnm_head"]
    me = ob.data
    hv = np.array([ob.matrix_world @ v.co for v in me.vertices], np.float64)
    uvl = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers["UVMap"].uv.foreach_get("vector", uvl)
    uvl = uvl.reshape(-1, 2)
    hp = [list(p.vertices) for p in me.polygons]
    # Third column: material index. It is constant per polygon, so clipping carries it along unchanged.
    huv = [np.column_stack([uvl[p.loop_start:p.loop_start + p.loop_total], np.full(p.loop_total, p.material_index)])
           for p in me.polygons]
    names = [m.name for m in me.materials]
    eyes = {names.index(n) for n in ("eye_sclera", "eye_iris", "eye_cornea")}
    ev = hv[np.unique(np.concatenate([p for p, u in zip(hp, huv) if int(u[0, 2]) in eyes]))]
    eye_head = (ev[:, 2].min() + ev[:, 2].max()) / 2
    eye_body = body["joints"][[122, 124], 2].mean()  # MHR eye joints

    tris, tri_uv = body["faces"], body["uv"][body["uv_faces"]].astype(np.float64)
    mesh, metrics = g.stitch_neck({"verts": hv, "polys": hp, "uv": huv},
                                  {"verts": body["verts"], "polys": tris.tolist(), "uv": list(tri_uv)},
                                  eye_head, eye_body)
    V, polys, uv, part, fr = (mesh[k] for k in ("verts", "polys", "uv", "part", "frame"))

    # Neck values of the Gate 1 maps in the first 12 mm above the seam, by angle.
    skin_id = names.index("facial_skin")
    lv, lu = [], []
    for p, u, q in zip(polys, uv, part):
        if q == 1 and int(round(u[0, 2])) == skin_id:
            lv += p
            lu.append(u[:, :2])
    lv, lu = np.array(lv), np.concatenate(lu)
    th, rad, hgt = fr.split(V[lv])
    sel = (hgt >= 0) & (hgt < 0.012) & (rad < 0.12)
    tex = os.path.join(a.gate1, "textures")
    vals = {k: skin.sample(skin.read_map(f"{tex}/{k}.png"), lu[sel]) for k in skin.TARGET}
    vals["albedo"] = skin.sample(skin.read_map(f"{tex}/composite_albedo.png", linear_rgb=True), lu[sel])
    micro_w = float(skin.sample(skin.read_map(f"{tex}/micro_normal_weight.png"), lu[sel]).mean())
    out_tex = os.path.join(a.out, f"textures_{a.name}")
    shutil.rmtree(out_tex, ignore_errors=True)
    shutil.copytree(tex, out_tex)
    bt = [p for p, q in zip(polys, part) if q == 0]
    bu = [u for u, q in zip(uv, part) if q == 0]
    bt_tri = g.triangulate(bt)
    bu_tri = np.concatenate([[(u[0], u[i], u[i + 1]) for i in range(1, len(u) - 1)] for u in bu])[..., :2]
    paint = skin.paint_body(V, bt_tri, bu_tri, body["joints"], fr, th[sel], vals, out_tex, a.res)

    def density(tri_xyz, tri_st):
        d1, d2 = tri_st[:, 1] - tri_st[:, 0], tri_st[:, 2] - tri_st[:, 0]
        area = np.linalg.norm(np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0]), axis=1)
        return np.sqrt(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() / area.sum())
    hs = [(p, u) for p, u, q in zip(polys, uv, part) if q == 1 and int(round(u[0, 2])) == skin_id and len(p) == 4]
    dens_h = density(V[np.array([p[:3] for p, _ in hs])], np.array([u[:3, :2] for _, u in hs]))
    dens_b = density(V[bt_tri], bu_tri)

    # Body material: a copy of the Gate 1 skin shader with its own maps.
    mat = bpy.data.materials.new("body_skin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    b, o = nt.nodes.new("ShaderNodeBsdfPrincipled"), nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(b.outputs[0], o.inputs["Surface"])
    src = next(n for n in me.materials[skin_id].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.subsurface_method = src.subsurface_method
    for key in ("Subsurface Radius", "Subsurface Scale", "IOR", "Sheen Weight", "Sheen Roughness", "Sheen Tint"):
        b.inputs[key].default_value = src.inputs[key].default_value
    for key, name, data in (("Base Color", "body_albedo", False), ("Roughness", "body_roughness_map", True),
                            ("Subsurface Weight", "body_sss_weight_map", True),
                            ("Specular IOR Level", "body_specular_map", True)):
        im = bpy.data.images.load(f"{out_tex}/{name}.png")
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image, n.name, n.label = im, name, name
        nt.links.new(n.outputs["Color"], b.inputs[key])
    src_micro = next(n for n in me.materials[skin_id].node_tree.nodes if n.type == "NORMAL_MAP" and "micro" in n.name)
    src_rep = next(n for n in me.materials[skin_id].node_tree.nodes if n.type == "MAPPING").inputs["Scale"].default_value[0]
    uvn, mp = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeMapping")
    ti, nm = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    uvn.uv_map = nm.uv_map = "UVMap"
    repeat = float(src_rep * dens_h / dens_b)  # same pore size in millimetres as on the head
    mp.inputs["Scale"].default_value = (repeat,) * 3
    ti.image = next(im for im in bpy.data.images if im.name.startswith("micro_normal_tile"))
    ti.name = ti.label = "micro_normal_tile"
    nm.name = nm.label = "micro_normal"
    nm.inputs["Strength"].default_value = src_micro.inputs["Strength"].default_value * micro_w
    nt.links.new(uvn.outputs[0], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], ti.inputs["Vector"])
    nt.links.new(ti.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs[0], b.inputs["Normal"])

    # Read now: the nodes are deleted before the GLB export, and touching a deleted node crashes Blender.
    shader = {"micro_normal_repeat": round(repeat, 2),
              "micro_normal_strength": round(float(nm.inputs["Strength"].default_value), 4),
              "sheen_weight": round(float(b.inputs["Sheen Weight"].default_value), 4),
              "sheen_roughness": round(float(b.inputs["Sheen Roughness"].default_value), 4)}

    new = bpy.data.meshes.new(f"track_b_{a.name}")
    new.from_pydata(V.tolist(), [], polys)
    new.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.concatenate([u[:, :2] for u in uv]).astype(np.float32).ravel())
    for m in list(me.materials) + [mat]:
        new.materials.append(m)
    new.polygons.foreach_set("material_index", np.array(
        [int(round(u[0, 2])) if q else len(names) for u, q in zip(uv, part)], np.int32))
    new.polygons.foreach_set("use_smooth", np.ones(len(polys), bool))
    if new.validate(verbose=False):
        raise SystemExit("stitched mesh had invalid faces")
    av = bpy.data.objects.new(f"track_b_{a.name}", new)
    bpy.context.scene.collection.objects.link(av)
    bpy.data.objects.remove(ob)
    base_vertices = len(V)
    # Gate 1 renders its head with one subdivision level; /verify needs modifiers applied for the neck dE.
    av.modifiers.new("render_smooth", "SUBSURF").levels = 1
    bpy.context.view_layer.objects.active = av
    av.select_set(True)
    bpy.ops.object.modifier_apply(modifier="render_smooth")
    for im in bpy.data.images:
        if im.source == "FILE" and not im.packed_file and im.users:
            im.pack()
    stem = os.path.join(a.out, f"track_b_{a.name}")
    bpy.ops.wm.save_as_mainfile(filepath=stem + ".blend", compress=False, copy=True)
    for m in av.data.materials:  # geometry-only GLB: glTF cannot carry the skin shading
        for n in [n for n in m.node_tree.nodes if n.type in ("TEX_IMAGE", "NORMAL_MAP")]:
            m.node_tree.nodes.remove(n)
    bpy.ops.export_scene.gltf(filepath=stem + ".glb", export_format="GLB", export_yup=True)

    after = file_hash(blend)
    if after != before:
        raise SystemExit("the frozen Gate 1 head changed during the run")
    metrics.update({"gate1_blend_sha256": before, "gate1_unchanged": True, "base_mesh_vertices": base_vertices,
                    "exported_vertices": len(av.data.vertices), "exported_polygons": len(av.data.polygons),
                    "body_skin": {**paint, **shader},
                    "wall_time_sec": round(time.time() - t0, 1)})
    apose = os.path.splitext(a.apose)[0] + ".json"
    if os.path.isfile(apose):
        with open(apose) as f:
            metrics["apose"] = json.load(f)
    path = os.path.join(a.out, "stitch_metrics.json")
    data = {}
    if os.path.isfile(path):
        with open(path) as f:
            data = json.load(f)
    data[a.name] = metrics
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(json.dumps(metrics, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["pose", "stitch"], required=True)
    ap.add_argument("--name", choices=["fitted", "loose"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate1", default=GATE1)
    ap.add_argument("--res", type=int, default=4096)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    a.raw = os.path.join(a.out, f"raw_mhr_{a.name}")
    a.apose = os.path.join(a.out, f"apose_{a.name}.npz")
    (stage_pose if a.stage == "pose" else stage_stitch)(a)


if __name__ == "__main__":
    main()
