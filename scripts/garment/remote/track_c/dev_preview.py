"""Development look at template geometry: CPU Cycles, no GPU lock needed. Not evidence for any gate.
  render-python dev_preview.py <blazer|shirt|skirt> <1|2> <out.png> [h]        coloured panels of the raw template
  render-python dev_preview.py --blend <fitted.blend> <out.png> [--max] [--close x z] [--tex]"""
import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase1"), os.path.join(HERE, "..")]
import body_fit as bf  # noqa: E402
import garment_common as gc  # noqa: E402

SHARED = "/home/higgs/garment-bench/shared_inputs"


def scene_setup(spp):
    sc = bpy.context.scene
    sc.render.engine, sc.cycles.device, sc.cycles.samples = "CYCLES", "CPU", spp
    sc.cycles.use_denoising = False
    sc.render.threads_mode, sc.render.threads = "FIXED", 16
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.55, 0.55, 1)
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "AREA"))
    sun.data.energy, sun.data.size = 60, 1.5
    sun.location = (-1.6, -2.2, 2.6)
    sun.rotation_euler = (Vector((0, 0, 1.1)) - sun.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(sun)
    b = sun.copy()
    b.location = (1.6, 2.2, 2.6)
    b.rotation_euler = (Vector((0, 0, 1.1)) - b.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(b)
    return sc


def body_object(b):
    me = bpy.data.meshes.new("body")
    me.from_pydata(b.v.tolist(), [], b.quads.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    o = bpy.data.objects.new("gnm_mannequin", me)
    m = bpy.data.materials.new("skin")
    m.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (0.75, 0.45, 0.33, 1)
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(o)


def shoot(sc, views, out, size=(620, 760)):
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.angle, cam.data.clip_start = np.radians(30), 0.01
    sc.render.resolution_x, sc.render.resolution_y = size
    ims = []
    for az, tgt, span in views:
        a = np.radians(az)
        d = Vector((np.sin(a), -np.cos(a), 0.0))
        cam.matrix_world = Matrix.Translation(Vector(tgt) + d * span / 2 / np.tan(np.radians(15))) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        sc.render.filepath = out + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath)
        px = np.empty(size[0] * size[1] * 4, np.float32)
        im.pixels.foreach_get(px)
        ims.append(px.reshape(size[1], size[0], 4))
        bpy.data.images.remove(im)
    os.remove(out + ".tmp.png")
    n = 4 if len(ims) > 3 else len(ims)
    rows = [np.concatenate(ims[i:i + n], 1) for i in range(0, len(ims), n)][::-1]
    a = np.concatenate(rows, 0)
    im = bpy.data.images.new("sheet", a.shape[1], a.shape[0])
    im.pixels.foreach_set(a.ravel())
    im.filepath_raw, im.file_format = out, "PNG"
    im.save()


def views_for(kind):
    if kind == "skirt":
        return [(a, (0, 0, 0.68), 0.9) for a in (0, 45, 90, 180)] + [(0, (0, 0, 1.0), 0.3), (90, (0.1, 0, 1.0), 0.3), (180, (0, 0, 1.0), 0.3), (180, (0, 0, 0.45), 0.4)]
    return [(a, (0, 0, 1.08), 0.95) for a in (0, 45, 90, 180)] + [(0, (0, 0, 1.30), 0.36), (35, (0.02, 0, 1.33), 0.36), (150, (0.02, 0, 1.33), 0.40), (180, (0, 0, 1.33), 0.40)]


def main():
    if sys.argv[1] == "--blend":
        out, big = sys.argv[3], "--max" in sys.argv
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[2]))
        kind = {"skirt": "skirt"}.get(gc.garment_objects()[0].get("garment_slot"), "x")
        gc.set_preset(gc.garment_objects(), gc.MAX_KEY if big else "base")
        body_object(bf.Body(gc.MAX_KEY if big else "base"))
        sc = scene_setup(24)
        v = views_for(kind)
        if "--close" in sys.argv:
            i = sys.argv.index("--close")
            v = [(float(sys.argv[i + 3]), (float(sys.argv[i + 1]), 0, float(sys.argv[i + 2])), float(sys.argv[i + 4]))]
            return shoot(sc, v, out, (1400, 1400))
        return shoot(sc, v, out)
    import build_gnm_templates as T
    kind, mode, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0085
    bpy.ops.wm.read_factory_settings(use_empty=True)
    t = time.time()
    body = bf.Body("base")
    meta = json.load(open(f"{SHARED}/gate1_garment/garment_meta.json"))["garments"][kind]
    ph = {v: T.Photo(f"{SHARED}/gate1_garment/cutouts", f"{kind}_{v}") for v in ("front", "back")[:mode]}
    t1 = time.time()
    panels, rep = T.build(kind, meta, ph, f"{SHARED}/mannequin/mannequin_landmarks.json", body, h)
    rep["sec_load"], rep["sec_build"] = round(t1 - t, 2), round(time.time() - t1, 2)
    V, F, *_ = T.triangles(panels)
    rep["tris"] = len(F)
    for p in panels:
        if p.main:
            g = body.gap(p.X.reshape(-1, 3))[0]
            rep.setdefault("gap_mm", {})[p.name] = (np.quantile(g, [0, 0.05, 0.5, 0.95, 1]) * 1000).round(1).tolist()
    print(json.dumps(rep))
    body_object(body)
    rng = np.random.default_rng(4)
    for p in panels:
        v, f, *_ = T.triangles([p])
        me = bpy.data.meshes.new(p.name)
        me.from_pydata(v.tolist(), [], f.tolist())
        me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
        m = bpy.data.materials.new(p.name)
        m.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (*(0.15 + 0.6 * rng.random(3)), 1)
        m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
        me.materials.append(m)
        o = bpy.data.objects.new(p.name, me)
        w = o.modifiers.new("w", "WIREFRAME") if "--wire" in sys.argv else None
        if w:
            w.thickness, w.use_replace = 0.0006, False
        bpy.context.scene.collection.objects.link(o)
    shoot(scene_setup(24), views_for(kind), out)


main()
