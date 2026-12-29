#!/usr/bin/env python3
"""Fit any raw garment mesh on the GNM mannequin. The same command for Tracks A-D. CPU, render-python. Never a verdict.

  render-python fit_garment.py --raw-mesh raw.glb --slot top|outer|skirt --fabric cotton_shirt --meta garment_meta.json \\
      --out-blend fitted.blend --out-glb web.glb [--textures-dir dir | --keep-existing-materials] [--licenses licences.json]

Writes next to --out-blend: <name>_extra.json (input of /verify --extra-metrics, with body_mask) and <name>_fit_report.json.
--textures-dir: base_color.png and optionally normal.png on the mesh's own UV layer.
--template tpl.npz instead of --raw-mesh (Track C): a clean cloth already built on the base mannequin, with its own web mesh. The repair and
mapping steps for scan-like meshes are skipped (they would delete folded lapels as inner walls); push-out, max body, thickness, materials,
body mask and export are the same code.
--keep-existing-materials: base colour (and normal) images of the raw file. Roughness and sheen always follow the contract.
"""
import argparse
import json
import os
import sys
import time

import bpy  # first: provides mathutils
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import body_fit as bf  # noqa: E402
import fabric as fb  # noqa: E402
import garment_common as gc  # noqa: E402
import mesh_ops as mo  # noqa: E402

BLEND_TRIS = 120_000  # working and archive density; the web mesh is reduced further
FABRIC_SLOT = {"wool_blazer": "outer", "tweed_skirt": "skirt", "cotton_shirt": "top"}


def garment_meta(path, slot, fabric):
    with open(path) as f:
        g = json.load(f)["garments"]
    hit = [(k, e) for k, e in g.items() if e["slot"] == slot and e["fabric"] == fabric] or [(k, e) for k, e in g.items() if e["slot"] == slot]
    if not hit:
        raise SystemExit(f"no garment with slot {slot} in {path}")
    return hit[0]


def linked_image(mat, socket):
    b = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat and mat.node_tree else None
    todo = [b.inputs[socket]] if b else []
    while todo:
        for l in todo.pop().links:
            if l.from_node.type == "TEX_IMAGE":
                return l.from_node.image
            todo += list(l.from_node.inputs)
    return None


def fabric_uv(m, w, label, sleeves, tile):
    """Weave coordinates in tile units: arc length around torso or sleeve, and length along it."""
    c = m.v[m.f]
    part = np.where(w[m.f].mean(1) > 0.5, np.sign(c[:, :, 0].mean(1)), 0)
    uv = np.zeros((len(m.f), 3, 2))
    for k in (0, 1, -1):
        s = part == k
        if not s.any():
            continue
        p = c[s]
        if k == 0:
            q, h = p[..., :2] - np.median(m.v[w < 0.5][:, :2], 0), p[..., 2]
            a = np.arctan2(q[..., 0], -q[..., 1])  # seam at centre back
        else:
            sl = sleeves[k]
            g = sl.axis.g
            near = bf.cKDTree(sl.axis.v).query(p.reshape(-1, 3))[1]
            t = sl.tan.v[near]
            r = p.reshape(-1, 3) - sl.axis.v[near]
            e1, e2 = sl.frame(t)
            q = np.c_[(r * e1).sum(1), (r * e2).sum(1)].reshape(-1, 3, 2)
            h = (g[near] + (r * t).sum(1)).reshape(-1, 3)
            a = np.arctan2(q[..., 1] * k, q[..., 0])
        a = np.where((np.ptp(a, axis=1) > np.pi)[:, None] & (a < 0), a + 2 * np.pi, a)
        # One circumference per part, rounded to whole tiles so that the pattern closes at the seam.
        rad = np.median(np.linalg.norm(q, axis=2))
        turns = max(1, round(2 * np.pi * rad / tile))
        uv[s] = np.stack([a / (2 * np.pi) * turns, h / tile], -1)
    return uv


def fit(m, meta, slot, spec, base, rep, inner_png):
    """Raw welded mesh (Z up, -Y front, any scale) -> cloth on the base mannequin. Returns weights, labels, sleeves."""
    lo, hi = (x / 1000 for x in spec["body_offset_mm"])
    v = m.v
    H = np.ptp(v[:, 2])
    m.v = v = v / H  # height 1 until the girth decides the scale
    v[:, 2] -= v[:, 2].min()
    low = v[(v[:, 2] > 0.15) & (v[:, 2] < 0.45)] if slot in ("top", "outer") else v
    v[:, 0] -= (v[:, 0].max() + v[:, 0].min()) / 2
    v[:, 1] -= np.median(low[:, 1])
    has_sleeves = slot in ("top", "outer")
    rep["small_holes_closed"] = mo.fill_small_holes(m, 0.12)
    v = m.v
    if has_sleeves:
        label, za, xa, rep["sleeves"] = bf.split_sleeves(m, meta)
        v = m.v
    else:
        label, za, xa = np.zeros(len(v), int), None, None

    # Uniform scale from girth, limited to plausible garment lengths.
    cfg = bf.SLOTS[slot]
    torso = v[label == 0]
    if has_sleeves:
        s = base_girth(base, 1.195) * cfg["ease"] / bf.girth(torso[torso[:, 2] < za], za - 0.05, 0.012)
    else:
        g = [bf.girth(v, z, 0.012) for z in np.linspace(0.5, 0.97, 24)]
        s = max(base_girth(base, 1.045) * cfg["ease"] / bf.girth(v, 0.97, 0.015), base_girth(base, 0.78) * cfg["ease"] / np.nanmax(g))
    scale = float(np.clip(s, *cfg["length"]))
    rep["scale"] = {"garment_height_m": round(scale, 4), "from_girth_m": round(float(s), 4), "raw_height_units": round(float(H), 5),
                    "factor_applied_to_raw": round(scale / H, 6)}
    m.v = v = v * scale
    if has_sleeves:
        za, xa = za * scale, xa * scale

    # Caps off, while the garment is still straight.
    rep["open_boundaries"] = ob = {}
    zmin, zmax = v[:, 2].min(), v[:, 2].max()

    def centre(z, sel):
        s = m.v[sel & (np.abs(m.v[:, 2] - z) < 0.015)]
        lo_, hi_ = s.min(0), s.max(0)
        return np.array([(lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2, z]), float(min(hi_[0] - lo_[0], hi_[1] - lo_[1]) / 2)

    def relabel(old_v):
        return label[bf.cKDTree(old_v).query(m.v)[1]]
    ends = [("bottom_hem", 0, zmin + 0.35 * (zmax - zmin), (0, 0, -1), 0.20)]
    ends.append(("collar" if slot == "top" else "collar_lapel" if slot == "outer" else "waistband", 0,
                 (za - 0.02) if has_sleeves else zmax - 0.10, (0, 0, 1), 0.07 if has_sleeves else 0.12))
    for name, k, z, ax, amax in ends:
        c, r = centre(z, label == 0)
        prev = m.v.copy()
        neck = ax[2] > 0 and has_sleeves
        wide = max(0.75 * meta["views"]["front"].get("neck_opening", {"width": 0.17})["width"] * (zmax - zmin), 0.065) if neck else np.inf
        ob[name] = mo.open_end(m, c, ax, min(0.6 * r, 0.05) if neck else 0.7 * r, 1.0, amax, wide)
        label = relabel(prev)
        if name == "collar_lapel":
            prev = m.v.copy()
            ob[name]["front_opening"] = mo.open_front(m, inner_png, meta["views"]["front"], xa, c[1], zmax - zmin, zmax)
            label = relabel(prev)
    if has_sleeves:
        for name, k in (("left_cuff", 1), ("right_cuff", -1)):
            s = m.v[label == k]
            z0, z1 = s[:, 2].min(), s[:, 2].max()
            end, mid = (s[np.abs(s[:, 2] - z) < 0.02].mean(0) for z in (z0 + 0.05, z0 + 0.55 * (z1 - z0)))
            start = s[np.abs(s[:, 2] - (z0 + 0.3 * (z1 - z0))) < 0.02]
            r = np.min(np.ptp(start, axis=0)[:2]) / 2
            prev = m.v.copy()
            ob[name] = mo.open_end(m, start.mean(0), end - mid, 0.7 * r, 0.5, 0.05)
            label = relabel(prev)
    prev = m.v.copy()
    rep["small_holes_closed"] += mo.fill_small_holes(m, 0.10)
    moves = []
    for inset in (0.008, 0.004):  # 12 mm reaches across a folded hem and slits the cloth; the second pass removes nicks that the first smoothing leaves
        mo.trim_rims(m, inset)
        moves.append(round(mo.smooth_rims(m) * 1000, 2))
    rep["rim_smoothing_max_move_mm"] = moves
    label = relabel(prev)
    v = m.v

    # Section-wise mapping.
    sleeves = {}
    mid = lo + 0.3 * (hi - lo)
    if has_sleeves:
        w = bf.sleeve_weight(m, label, za, xa)
        at = lambda p, x: p[np.abs(np.abs(p[:, 0]) - x) < 0.012][:, 2].max()
        z_sh = at(v[w < 0.5], 0.72 * xa)
        body_sh = at(base.trunk, 0.115)
        dz = body_sh + mid - z_sh
        hem = v[:, 2].min() + dz
        q, r = bf.map_torso(v, w, base, slot, dz, mid + 0.002, hem)
        rep["torso"] = r | {"hem_z_m": round(float(hem), 3), "shoulder_shift_m": round(float(dz), 3)}
        z_top = at(v[w < 0.6], 0.95 * xa) if (np.abs(np.abs(v[w < 0.6][:, 0]) - 0.95 * xa) < 0.012).any() else z_sh
        for k in (1, -1):
            sleeves[k] = sl = bf.Sleeve(v, label == k, k, za, xa, z_top, base, slot, mid + 0.002)
            s = np.sign(v[:, 0]) == k
            ws = w[s][:, None]
            q[s] = q[s] * (1 - ws) + sl(v[s]) * ws
            rep.setdefault("sleeve_length_scale", {})["left" if k > 0 else "right"] = round(sl.k, 3)
        # The armhole band has no reliable target of its own: bend it between torso and sleeve.
        x = np.abs(v[:, 0]) - xa
        band = (x > -0.07) & (x < 0.055) & (v[:, 2] > za - 0.05)
        q = bf.rigid_blend(v, q, m.f, band)
        wide = (x > -0.10) & (x < 0.09) & (v[:, 2] > za - 0.09)
        q = v + bf.iron(q - v, v, m.f, wide)  # buckles out, folds of the raw cloth stay
    else:
        w = np.zeros(len(v))
        dz = 1.068 - v[:, 2].max()
        q, r = bf.map_torso(v, w, base, slot, dz, mid + 0.001, v[:, 2].min() + dz)
        rep["torso"] = r | {"hem_z_m": round(float(v[:, 2].min() + dz), 3)}
    m.v = q
    return w, label, sleeves


def base_girth(body, z):
    return bf.girth(body.trunk, z, 0.006)


def contact_zone(p, body, slot):
    """Where cloth rests on the body: shoulder tops, or the waistband."""
    if slot in ("skirt", "bottom"):
        return p[:, 2] > 1.015
    i = body.surface[body.kd.query(p)[1]]
    return np.isin(body.surf_dom[i], ["left_shoulder", "right_shoulder"]) & (body.n[i][:, 2] > 0.55) & (np.abs(p[:, 0]) > 0.07)


def covered_skin(body, p, f, rim, keep_mm=70):
    """Skin vertices with this garment directly outside them, further than keep_mm from every open edge."""
    tree = bf.BVHTree.FromPolygons(p.tolist(), f.tolist())
    kd = bf.cKDTree(rim)
    ids = body.surface[((body.v[body.surface] > p.min(0)) & (body.v[body.surface] < p.max(0))).all(1)]
    ids = ids[(kd.query(body.v[ids])[0] > keep_mm / 1000) & ~np.array([("hand" in d or d == "head") for d in body.surf_dom[ids]])]
    out = []
    for i in ids:
        h = tree.ray_cast(Vector(body.v[i] + body.n[i] * 1e-4), Vector(body.n[i]), 0.09)
        if h[0] is not None and body.tree.find_nearest(h[0])[3] > 0.5 * h[3] - 1e-4:
            out.append(i)
    return np.array(out, int)


def solid(p, p_max, f, uvs, mat, thick, bnd_dir):
    """Outer and inner wall plus rim, the same topology on both bodies. The rim has its own vertices, so its edge stays sharp."""
    n = len(p)
    a, b = bnd_dir[:, 0], bnd_dir[:, 1]
    k = len(a)
    F = [f + n, f[:, ::-1]]
    r = 2 * n + np.arange(k)  # rim corners: inner a, inner b, outer a, outer b
    ia, ib, oa, ob = r, r + k, r + 2 * k, r + 3 * k
    F += [np.c_[ob, oa, ia], np.c_[ob, ia, ib]]
    V = []
    for q in (p, p_max):
        o = q + mo.vertex_normals(q, f) * thick
        V.append(np.concatenate([q, o, q[a], q[b], o[a], o[b]]))
    return V, np.concatenate(F), a, b


def load_template(path):
    """tpl.npz: v, f, uv (corner), cloth_uv (corner, metres), main (vertex: True for the body of the garment, False for parts lying on it), web_*."""
    z = np.load(path)
    return [(mo.Mesh(z[k + "v"], z[k + "f"], z[k + "uv"]), z[k + "cloth_uv"], z[k + "main"]) for k in ("", "web_")]


def weld(m, main):
    """Joins seam vertices with identical positions; faces keep their order, so corner UVs stay valid."""
    _, idx, inv = np.unique(np.round(m.v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    m.v, m.f = m.v[idx], inv.ravel()[m.f]
    ok = (m.f[:, 0] != m.f[:, 1]) & (m.f[:, 1] != m.f[:, 2]) & (m.f[:, 0] != m.f[:, 2])
    return main[idx], ok


def push_layers(p, f, main, body, lo, start=None, log=None, big=None):
    """Push-out for a garment with parts on top (collar, lapels, flaps): they ride on the cloth below, then keep clear of the skin themselves.
    With big (the max body) the cloth is first carried over from body to big."""
    out = p.copy()
    for sel in (main, ~main):
        ids = np.flatnonzero(sel)
        if not len(ids):
            continue
        idx = np.full(len(p), -1)
        idx[ids] = np.arange(len(ids))
        g = idx[f[sel[f].all(1)]]
        lg = log.setdefault("cloth" if sel is main else "parts", {})
        if sel is main:
            q = bf.to_max(p[ids], g, body, big, lo, log=lg) if big else bf.push_out(p[ids], g, body, lo, log=lg)
        else:
            q = p[ids] + bf.interpolate(p[main], (out - p)[main], p[ids], k=6)
            q = bf.push_out(q, g, big or body, lo, log=lg)
        out[ids] = q
    return out


def web_from(d, uvs, main, uv_names, bodies, lo, thick, limit):
    """Web version of a template: its own coarser grid instead of a decimated copy."""
    log = {}
    p = push_layers(d.v, d.f, main, bodies[0], lo, log=log.setdefault("base", {}))
    pm = push_layers(p, d.f, main, bodies[0], lo, log=log.setdefault("max", {}), big=bodies[1])
    V, F, U, M = double_wall(d, uvs, uv_names, p, pm, thick)
    if len(F) > limit:
        raise SystemExit(f"template web mesh has {len(F)} triangles, more than {limit}")
    return V, F, U, M, log


def web_mesh(me, uv_names, full, full_max, bodies, lo, thick, limit):
    target = limit // 2 - 700
    while True:
        dec = mo.decimate(me, target, "web")
        d, uvs = mo.from_blender(dec)
        bpy.data.meshes.remove(dec)
        e, c = np.unique(np.sort(d.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
        total = 2 * len(d.f) + 2 * int((c == 1).sum())
        if total <= limit:
            break
        target -= (total - limit) // 2 + 50
    log = {}
    p = bf.push_out(d.v, d.f, bodies[0], lo, log=log.setdefault("base", {}))
    pm = bf.push_out(p + bf.interpolate(full, full_max - full, d.v), d.f, bodies[1], lo, log=log.setdefault("max", {}))
    return *double_wall(d, uvs, uv_names, p, pm, thick), log


def double_wall(d, uvs, uv_names, p, pm, thick):
    he = d.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.sort(he, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    V, F, _, _ = solid(p, pm, d.f, uvs, d.mat, thick, he[b])
    fi, ci = np.repeat(np.arange(len(d.f)), 3)[b], np.tile(np.arange(3), len(d.f))[b]
    U = {}
    for k in uv_names:
        x = uvs[k]
        ua, ub = x[fi, ci], x[fi, (ci + 1) % 3]
        U[k] = np.concatenate([x, x[:, ::-1], np.stack([ub, ua, ua], 1), np.stack([ub, ua, ub], 1)])
    M = np.concatenate([d.mat, d.mat, d.mat[fi], d.mat[fi]])
    return V, F, U, M


def build_object(name, v, v_max, f, uvs, mat, mats, active):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    for k in uvs:
        me.uv_layers.new(name=k).uv.foreach_set("vector", np.asarray(uvs[k], np.float32).ravel())
    me.uv_layers.active = me.uv_layers[active]
    me.uv_layers[active].active_render = True
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.polygons.foreach_set("material_index", mat.astype(np.int32))
    for x in mats:
        me.materials.append(x)
    me.validate(clean_customdata=False)  # decimation can leave a few duplicate faces
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    ob.shape_key_add(name=gc.MAX_KEY).data.foreach_set("co", v_max.astype(np.float32).ravel())
    return ob


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-mesh")
    ap.add_argument("--template", help="tpl.npz of Track C; needs --textures-dir")
    ap.add_argument("--slot", choices=["top", "outer", "skirt", "bottom"], required=True)
    ap.add_argument("--fabric", choices=sorted(fb.FABRICS), required=True)
    ap.add_argument("--meta", required=True, help="garment_meta.json; cutouts/ next to it is used when present")
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--out-glb", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--textures-dir")
    g.add_argument("--keep-existing-materials", action="store_true")
    ap.add_argument("--licenses", help="JSON list of {name, license} of the conversion model, copied into the extra metrics")
    a = ap.parse_args()
    if bool(a.raw_mesh) == bool(a.template) or (a.template and not a.textures_dir):
        ap.error("give --raw-mesh, or --template with --textures-dir")
    if a.slot == "bottom":
        raise SystemExit("slot bottom (trousers) is in the contract, but no trousers are tested in this benchmark and leg fitting does not exist")
    t0 = time.time()
    contract = fb.contract()
    fb.check_contract(contract, a.fabric)
    spec = contract["slots"][a.slot]
    lo = spec["body_offset_mm"][0] / 1000
    key, meta = garment_meta(a.meta, a.slot, a.fabric)
    cut = os.path.join(os.path.dirname(os.path.abspath(a.meta)), "cutouts", meta["views"]["front"]["key"])
    name = os.path.splitext(os.path.basename(a.out_blend))[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out_blend)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_glb)), exist_ok=True)
    rep = {"garment": key, "slot": a.slot, "fabric": a.fabric, "gate_verdict": None}

    if a.template:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        (m, cloth_uv, main_), (wm, wcloth_uv, wmain) = load_template(a.template)
        raw_tris, raw_mats = len(m.f), []
        tile = fb.FABRICS[a.fabric]["tile"]
        main_, ok = weld(m, main_)
        cloth_uv = cloth_uv[ok] / tile
        m.f, m.uv, m.mat = m.f[ok], m.uv[ok], m.mat[ok]
        wmain, ok = weld(wm, wmain)
        wcloth_uv = wcloth_uv[ok] / tile
        wm.f, wm.uv, wm.mat = wm.f[ok], wm.uv[ok], wm.mat[ok]
        rep["raw"] = {"triangles": raw_tris, "source": "GNM template", "boundary_loops": len(mo.rim_loops(m))}
        bodies = [bf.Body("base"), bf.Body(gc.MAX_KEY)]
        rep["push_base"], rep["push_max"] = {}, {}
        m.v = push_layers(m.v, m.f, main_, bodies[0], lo, log=rep["push_base"])
        vmax = push_layers(m.v, m.f, main_, bodies[0], lo, log=rep["push_max"], big=bodies[1])
    else:
        m, raw_mats, raw_tris = mo.load(a.raw_mesh)
        rep["raw"] = {"triangles": raw_tris, "after_cleaning": len(m.f), "vertices": len(m.v), "size_units": np.ptp(m.v, 0).round(4).tolist(), "boundary_loops": len(mo.rim_loops(m))}
        if len(m.f) > BLEND_TRIS:
            d = mo.decimate(mo.to_blender(m, "raw"), BLEND_TRIS)
            m = mo.clean(mo.from_blender(d)[0])
            rep["raw"]["reduced_to"] = len(m.f)
        m = mo.outward(m)
        if os.path.isfile(cut + "_mask.png"):
            R, rep["axes"] = mo.find_axes(m, mo.photo_silhouette(cut + "_mask.png"), a.slot)
            m.v = m.v @ R.T
        else:
            rep["axes"] = {"note": "no cutout mask next to the metadata: importer axes kept"}
        m, frac, gone = mo.drop_inner_wall(m, 0.025 * np.ptp(m.v[:, 2]))
        rep["double_wall"] = {"area_fraction_with_wall_behind": round(frac, 3), "inner_faces_removed": gone}
        bodies = [bf.Body("base"), bf.Body(gc.MAX_KEY)]
        if len(m.f) < 12000:  # too coarse to follow the body: split long edges evenly
            me = mo.to_blender(m, "sub")
            ob = bpy.data.objects.new("sub", me)
            bpy.context.scene.collection.objects.link(ob)
            s = ob.modifiers.new("s", "SUBSURF")
            s.subdivision_type, s.levels = "SIMPLE", 1 if len(m.f) > 3000 else 2
            m = mo.from_blender(bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())))[0]
            rep["raw"]["subdivided_to"] = len(m.f)

        w, label, sleeves = fit(m, meta, a.slot, spec, bodies[0], rep, cut + "_inner.png")
        hi = spec["body_offset_mm"][1] / 1000
        rep["push_base"], rep["push_max"] = {}, {}
        m.v = bf.push_out(m.v, m.f, bodies[0], lo, contact_zone(m.v, bodies[0], a.slot), hi, log=rep["push_base"])
        vmax = bf.to_max(m.v, m.f, bodies[0], bodies[1], lo, log=rep["push_max"])
    # Thickness grows along the face normals: they must point away from the body.
    if not a.template:  # template panels are already oriented
        n, area = m.fn()
        gap, d = bodies[0].gap(m.v[m.f].mean(1))
        lab = mo.components(len(m.v), m.edges()[0])[m.f[:, 0]]
        vote = np.bincount(lab, (n * d).sum(1) * area * (gap < 0.05))
        mo.flip(m, vote[lab] < 0)
        rep["components_flipped"] = int((vote < 0).sum())

    # Materials.
    used = np.unique(m.mat)
    remap = np.zeros(max(used) + 1, int)
    remap[used] = np.arange(len(used))
    m.mat = remap[m.mat]
    colours, src = fb.cloth_colours(cut + "_delit_rgba.png", a.fabric)
    base = [None] * len(used)
    normal = [None] * len(used)
    if a.textures_dir:
        if m.uv is None:
            raise SystemExit("--textures-dir needs a UV layer on the raw mesh")
        pick = lambda k: next((os.path.join(a.textures_dir, k + e) for e in (".png", ".jpg") if os.path.isfile(os.path.join(a.textures_dir, k + e))), None)
        if not pick("base_color"):
            raise SystemExit(f"no base_color.png in {a.textures_dir}")
        base = [fb.file_image(pick("base_color"), True)] * len(used)
        normal = [fb.file_image(pick("normal"), False) if pick("normal") else None] * len(used)
    elif a.keep_existing_materials and m.uv is not None:
        base = [linked_image(raw_mats[i], "Base Color") for i in used]
        normal = [linked_image(raw_mats[i], "Normal") for i in used]
    atlas = m.uv is not None and any(base)
    mats = [] if a.template else [fb.make(f"{name}_{a.fabric}" + (f"_{i}" if len(used) > 1 else ""), a.fabric, "UVMap", b, k, colours) for i, (b, k) in enumerate(zip(base, normal))]
    web_mats = mats
    if a.template:  # the .blend adds the thread normal on top of the photo relief; glTF has one normal map, so the web keeps the baked one
        mats = [fb.make(f"{name}_{a.fabric}", a.fabric, "UVMap", base[0], normal[0], colours, detail=True)]
        web_mats = [fb.make(f"{name}_{a.fabric}_web", a.fabric, "UVMap", *(fb.file_image(pick(k), k == "base_color") for k in ("base_color_web", "normal_web")), colours)]
    rep["material"] = {"base_colour": "texture of the raw mesh or --textures-dir" if atlas else f"weave tile, yarn colour from {src}", "weave_tile_m": fb.FABRICS[a.fabric]["tile"]}
    uvs = {"UVMap": m.uv} if m.uv is not None else {}
    uvs[fb.FABRIC_UV] = cloth_uv if a.template else fabric_uv(m, w, label, sleeves, fb.FABRICS[a.fabric]["tile"])
    active = "UVMap" if atlas else fb.FABRIC_UV
    if not atlas:
        uvs = {fb.FABRIC_UV: uvs[fb.FABRIC_UV], **{k: x for k, x in uvs.items() if k != fb.FABRIC_UV}}

    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o)
    thick = spec["solidify_thickness_mm"] / 1000
    ob = build_object(name, m.v, vmax, m.f, uvs, m.mat, mats, active)
    ob["garment_slot"], ob["garment_fabric"] = a.slot, a.fabric

    # Web version from the same cloth.
    limit = contract["quality_and_runtime_gates"]["web_target_max_triangles"] - 200
    if a.template:
        V, F, U, M, rep["push_web"] = web_from(wm, {"UVMap": wm.uv, fb.FABRIC_UV: wcloth_uv}, wmain, list(uvs), bodies, lo, thick, limit)
    else:
        flat = ob.data.copy()
        tmp = bpy.data.objects.new("flat", flat)
        tmp.shape_key_clear()
        bpy.data.objects.remove(tmp)
        V, F, U, M, rep["push_web"] = web_mesh(flat, list(uvs), m.v, vmax, bodies, lo, thick, limit)
    web = build_object(name + "_web", V[0], V[1], F, U, M, web_mats, active)
    rep["web_triangles"] = len(web.data.polygons)

    # Covered skin, valid on both bodies.
    rim = np.unique(m.boundary())
    masks = [covered_skin(b, p, m.f, p[rim]) for b, p in zip(bodies, (m.v, vmax))]
    mask = np.intersect1d(*masks)
    rep["body_mask_vertices"] = len(mask)
    ob["body_mask_indices"] = mask.astype(int).tolist()
    web["body_mask_count"] = len(mask)

    for o in bpy.context.scene.objects:
        o.select_set(o == web)
    bpy.context.view_layer.objects.active = web
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(a.out_glb), export_format="GLB", export_yup=True, use_selection=True, export_extras=True,
                              export_morph=True, export_morph_normal=True, export_image_format="JPEG", export_jpeg_quality=92)
    bpy.data.objects.remove(web)
    s = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    s.thickness, s.offset, s.use_rim, s.use_even_offset = thick, 1.0, True, False
    e = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
    e.split_angle, e.use_edge_sharp = np.radians(50), False
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out_blend), compress=True)

    # Facts about the result.
    for b, p, k in zip(bodies, (m.v, vmax), ("base", "max")):
        g, _ = b.gap(p)
        c = contact_zone(p, b, a.slot) if k == "base" or a.slot != "skirt" else p[:, 2] > 1.015
        rep[f"offset_mm_{k}"] = {"min": round(float(g.min() * 1000), 2), "contact_zone_p5_p50_p95": (np.quantile(g[c], [0.05, 0.5, 0.95]) * 1000).round(2).tolist(),
                                 "all_p50_p95": (np.quantile(g, [0.5, 0.95]) * 1000).round(1).tolist(), "contract_range": spec["body_offset_mm"]}
    loops = [(m.v[i].mean(0), p) for i, p in mo.rim_loops(m) if p > 0.10]
    rep["rims_after_fit"] = [{"centre_m": c.round(3).tolist(), "perimeter_m": round(p, 3)} for c, p in loops]
    rep["expected_open_boundaries"] = spec["open_boundaries"]
    rep["seconds"] = round(time.time() - t0, 1)
    extra = {"raw_poly_count": raw_tris, "body_mask": {"vertex_indices": mask.tolist(), "rule": "covered on both bodies, 70 mm from every open edge (nearer skin is seen through collar, cuffs and hem)"},
             "licenses": [{"name": "google/gnm-v4 (body surface)", "license": "Apache-2.0"}, {"name": "facebook/sam2.1-hiera-large (cutouts)", "license": "Apache-2.0"},
                          {"name": "Blender / bpy 5.2.6 (offline fitting tool)", "license": "GPL-3.0-or-later"}] + (json.load(open(a.licenses)) if a.licenses else [])}
    stem = os.path.join(os.path.dirname(os.path.abspath(a.out_blend)), name)
    with open(stem + "_extra.json", "w") as f:
        json.dump(extra, f)
    with open(stem + "_fit_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
