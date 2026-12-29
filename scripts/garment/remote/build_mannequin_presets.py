#!/usr/bin/env python3
"""Build the two fixed A-pose mannequins and their landmarks. CPU only, render-python.

  build_mannequin_presets.py [--out outputs/mannequin]

base                 the frozen Track A mesh, vertex positions untouched
max_weight_shoulder  base + displacement of the GNM Body skel_*/body_* sliders, posed with the same joint rotations.
                     Sliders are solved so that every trunk section grows 18 % in area (= volume) and the shoulder
                     joints move 10 % apart, while heights and limb lengths stay. The head keeps its exact shape.

Vertex order is the GNM Body order in every file. Output coordinates: Blender (+Z up, -Y front, +X subject-left), metres.
"""
import argparse
import hashlib
import json
import os
import sys

import bpy
import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "remote", "track_a"))
from body_model import Body, Slicer, rodrigues, shade, sheet  # noqa: E402

TRUNK = ["hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg"]
UP = np.array([0, 1.0, 0])
VOLUME_SCALE = 1.18
to_blender = lambda p: np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def posed_basis(b, rot, dV, dJ):
    """Posed displacement per unit slider. LBS is linear in the rest shape when the rotations are fixed."""
    n = len(b.joints)
    G = np.zeros((n, 3, 3))
    dP = np.zeros_like(dJ)
    for i, name in enumerate(b.joints):
        p, R = b.parents[i], rodrigues(np.asarray(rot.get(name, (0, 0, 0)), float))
        G[i] = R if p < 0 else G[p] @ R
        dP[:, i] = dJ[:, i] if p < 0 else dP[:, p] + (dJ[:, i] - dJ[:, p]) @ G[p].T
    dT = dP - np.einsum("jab,kjb->kja", G, dJ)
    Rv = np.einsum("jv,jab->vab", b.W, G)
    return np.einsum("vab,kvb->kva", Rv, dV, optimize=True) + np.einsum("jv,kja->kva", b.W, dT, optimize=True), dP


def section_area(sl, V, y):
    p = sl.points(V, TRUNK, [0, y, 0], UP)[2]
    return ConvexHull(p[:, [0, 2]]).volume


def solve_max(b, sl, F, J, dPV, dPJ, names, preset):
    """Gauss-Newton with unit Gaussian priors; the prior mean is +weight_delta_sigma on the overall-fullness slider."""
    j = b.j
    hip, sh = J[j("left_leg"), 1], J[j("left_arm"), 1]
    ys = np.linspace(hip - 0.03, sh - 0.075, 16)
    a0 = np.array([section_area(sl, F, y) for y in ys])
    prior = np.zeros(len(dPV))
    prior[names.index("body_000")] = preset["weight_delta_sigma"]
    x = prior.copy()
    lengths = [(f"{s}_{u}", f"{s}_{v}") for s in ("left", "right")
               for u, v in (("arm", "elbow"), ("elbow", "hand"), ("leg", "knee"), ("knee", "foot"))]
    heights = ["left_arm", "right_arm", "left_leg", "right_leg", "left_knee", "right_knee", "left_foot", "right_foot", "neck", "head"]

    def residual(x):
        V, P = F + np.tensordot(x, dPV, 1), J + np.tensordot(x, dPJ, 1)
        r = [(np.array([section_area(sl, V, y) for y in ys]) / a0 - VOLUME_SCALE) / 0.01]
        w = lambda q: q[j("left_arm"), 0] - q[j("right_arm"), 0]
        r.append([(w(P) / w(J) - preset["shoulder_width_scale"]) / 0.003])
        r.append([(P[j(k), 1] - J[j(k), 1]) / 0.002 for k in heights])
        r.append([(np.linalg.norm(P[j(u)] - P[j(v)]) - np.linalg.norm(J[j(u)] - J[j(v)])) / 0.002 for u, v in lengths])
        r.append([(P[j("head"), 2] - J[j("head"), 2]) / 0.004])
        return np.concatenate(r)

    for _ in range(6):
        r = residual(x)
        D = np.stack([(residual(x + e) - r) / 0.05 for e in np.eye(len(x)) * 0.05], 1)
        x = x - np.linalg.solve(D.T @ D + np.eye(len(x)), D.T @ r + x - prior)
    return x, ys, a0


def blend_head(b, F, delta, head_map, exact):
    """Head: rigid shift only. Biharmonic transition between the exact head zone and the body below the collar."""
    nv = len(F)
    ex = head_map[exact]
    shift = np.median(delta[ex], 0) * [0, 1, 1]
    q = b.quads
    e = np.unique(np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv)).tocsr()
    L = eye(nv) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    fixed, fix = np.zeros(nv, bool), np.zeros((nv, 3))
    fixed[ex] = True
    fix[ex] = shift - delta[ex]
    d, _ = cKDTree(F[head_map[~exact]]).query(F)
    fixed |= ~b.groups["head"] & (d > 0.045)
    free = np.flatnonzero(~fixed)
    LL = (L.T @ L).tocsc()
    fix[free] = splu(LL[free][:, free].tocsc()).solve(-(LL[free][:, fixed] @ fix[fixed]))
    out = delta + fix
    out[ex] = shift
    return out, shift


def ring(sl, V, joints, c, n, side=0):
    """Closed contour of a plane section as points ordered by angle, with its hull girth."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    p = sl.points(V, joints, np.asarray(c, float), n)[2]
    if side:
        p = p[p[:, 0] * side > 0]
    u = np.cross(n, [0, 0, 1.0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    ctr = (p.min(0) + p.max(0)) / 2
    p = p[np.argsort(np.arctan2((p - ctr) @ w, (p - ctr) @ u))]
    return {"center": to_blender(ctr), "normal": to_blender(n), "girth_cm": ConvexHull(np.stack([p @ u, p @ w], 1)).area * 100,
            "points": to_blender(p)}


def landmarks(b, sl, V, J, z):
    j = b.j
    P = lambda n: J[j(n)]
    body = TRUNK + ["left_shoulder", "right_shoulder", "neck"]
    out = {"joints": {n: to_blender(J[i]) for i, n in enumerate(b.joints) if "_eye" not in n}}
    # Collar plane: 25 deg lower at the front. Raised in 2 mm steps until it clears the shoulder tops.
    tilt = np.array([0, np.cos(np.radians(25)), np.sin(np.radians(25))])
    for y in np.arange(z["neck_base"], 1.42, 0.002):
        c = [0, y, J[b.j("neck"), 2]]
        if np.ptp(sl.points(V, body, c, tilt)[2][:, 0]) < 0.15:
            break
    rings = {"neck_base": ring(sl, V, body, c, tilt)}
    for k in ("bust", "waist", "hip", "waist_contract_z", "hip_contract_z"):
        rings[k] = ring(sl, V, TRUNK, [0, z[k], 0], UP)
    for s, k in (("left", 1), ("right", -1)):
        arm, fore = P(f"{s}_elbow") - P(f"{s}_arm"), P(f"{s}_hand") - P(f"{s}_elbow")
        rings[f"upper_arm_{s}"] = ring(sl, V, [f"{s}_arm", f"{s}_elbow"], P(f"{s}_arm") + 0.4 * arm, arm)
        rings[f"elbow_{s}"] = ring(sl, V, [f"{s}_arm", f"{s}_elbow"], P(f"{s}_elbow"), arm + fore)
        rings[f"wrist_{s}"] = ring(sl, V, [f"{s}_elbow", f"{s}_hand"], P(f"{s}_elbow") + 0.95 * fore, fore)
        legs = [f"{s}_leg", f"{s}_knee", f"{s}_foot"]
        rings[f"thigh_{s}"] = ring(sl, V, legs, P(f"{s}_leg") + 0.35 * (P(f"{s}_knee") - P(f"{s}_leg")), UP, k)
        rings[f"knee_{s}"] = ring(sl, V, legs, P(f"{s}_knee"), UP, k)
        rings[f"ankle_{s}"] = ring(sl, V, legs, P(f"{s}_foot") + [0, 0.02, 0], UP, k)
        # Acromion: highest skin point above the shoulder joint.
        sk = np.flatnonzero(b.groups["skin_exterior"] & (np.linalg.norm((V - P(f"{s}_arm"))[:, [0, 2]], axis=1) < 0.018)
                            & (V[:, 1] > P(f"{s}_arm")[1]))
        out[f"shoulder_{s}"] = {"joint": to_blender(P(f"{s}_arm")), "acromion_surface": to_blender(V[sk[V[sk, 1].argmax()]]),
                                "acromion_vertex": int(sk[V[sk, 1].argmax()])}
        out[f"wrist_{s}"], out[f"knee_{s}"], out[f"ankle_{s}"] = (to_blender(P(f"{s}_{n}")) for n in ("hand", "knee", "foot"))
    out["pelvis"] = to_blender(P("hips"))
    out["rings"] = rings
    return out


def web_materials(size=2048):
    """glTF keeps no subsurface scattering or node math: rebuild each material from its albedo, roughness and normal maps."""
    small = {}

    def tex(nt, im, x):
        if im.name not in small:
            c = im.copy()
            if max(c.size) > size:
                c.scale(size, size)
            c.pack()
            small[im.name] = c
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = small[im.name]
        n.location = (x, 0)
        return n
    for m in [s.material for s in bpy.data.objects["gnm_mannequin"].material_slots]:
        nt = m.node_tree
        images = {n.image.name.rsplit(".png")[0]: n.image for n in nt.nodes if n.type == "TEX_IMAGE" and n.image}
        old = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        const = {k: (tuple(old.inputs[k].default_value) if k == "Base Color" else old.inputs[k].default_value)
                 for k in ("Base Color", "Roughness")}
        nt.nodes.clear()
        bsdf, out = nt.nodes.new("ShaderNodeBsdfPrincipled"), nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs[0])
        for k, v in const.items():
            bsdf.inputs[k].default_value = v
        pick = lambda *s: next((im for n, im in images.items() if any(x in n for x in s)), None)
        if (im := pick("albedo")):
            nt.links.new(tex(nt, im, -600).outputs["Color"], bsdf.inputs["Base Color"])
        if (im := pick("roughness")):
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(tex(nt, im, -900).outputs["Color"], sep.inputs[0])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        if (im := pick("macro_normal", "body_normal")):
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tex(nt, im, -1200).outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
        if "cornea" in m.name:
            bsdf.inputs["Base Color"].default_value = (0, 0, 0, 1)  # a white shell greys the iris; keep only its reflection
            bsdf.inputs["Alpha"].default_value = 0.05
        if "iris" in m.name:
            bsdf.inputs["Specular IOR Level"].default_value = 0.0
        if "cornea" in m.name:
            bsdf.inputs["Roughness"].default_value = 0.04


def write_assets(src, V, path, preset):
    """Same .blend, materials and packed textures as Track A; only positions and names change."""
    bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
    ob = next(o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) == len(V))
    ob.name = ob.data.name = "gnm_mannequin"
    ob["body_preset"] = preset
    old = np.empty(V.size, np.float32)
    ob.data.vertices.foreach_get("co", old)
    if preset != "base":
        ob.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        ob.data.update()
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1
    bpy.ops.wm.save_as_mainfile(filepath=path + ".blend", compress=False, copy=True)
    ob.modifiers.clear()
    web_materials()
    for o in [o for o in bpy.data.objects if o != ob]:
        bpy.data.objects.remove(o)
    bpy.ops.export_scene.gltf(filepath=path + ".glb", export_format="GLB", export_yup=True, export_image_format="JPEG",
                              export_image_quality=90)
    return float(np.abs(old.reshape(-1, 3) - V).max() * 1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "mannequin"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = {k: os.path.join(ROOT, "assets", "avatar", f"gnm_mannequin{k}") for k in (".blend", "_params.json", "_params.npz")}
    with open(os.path.join(ROOT, "specs", "garment_contract.json")) as f:
        preset = json.load(f)["mannequin"]["body_slider_presets"]["max_weight_shoulder"]
    with open(src["_params.json"]) as f:
        par = json.load(f)
    npz = np.load(src["_params.npz"])
    b = Body()
    sl = Slicer(b)
    F, J = npz["vertices"].astype(float), npz["joints"].astype(float)
    if F.shape != (37105, 3) or par["identity_names"] != b.names:
        raise SystemExit("frozen parameters do not match gnm_body.npz")

    sk, bo = b.idx("skel"), b.idx("body")
    names = [f"skel_pca_{i}" for i in range(len(sk))] + [b.names[i] for i in bo]
    dV = b.sym(np.concatenate([np.tensordot(b.skel_map, b.VB[sk].astype(float), 1), b.VB[bo].astype(float)]))
    dJ = b.symj(np.concatenate([np.tensordot(b.skel_map, b.JB[sk].astype(float), 1), b.JB[bo].astype(float)]))
    dPV, dPJ = posed_basis(b, par["rotations_axis_angle_world"], dV, dJ)
    x, ys, a0 = solve_max(b, sl, F, J, dPV, dPJ, names, preset)
    delta, dj = np.tensordot(x, dPV, 1), np.tensordot(x, dPJ, 1)
    delta, shift = blend_head(b, F, delta, npz["head_map"], npz["exact_head"])
    for n in ("head", "left_eye", "right_eye"):
        dj[b.j(n)] = shift
    M = F + delta
    drop = M[:, 1].min() - F[:, 1].min()
    M[:, 1] -= drop
    delta, JM = M - F, J + dj - [0, drop, 0]

    # --- measurements on both bodies, same planes -------------------------------------------------------------------
    grid = np.arange(0.74, 1.26, 0.005)
    girth = lambda V, y: sl.girth(V, TRUNK, [0, y, 0], UP)
    pick = lambda lo, hi, f: float(max(grid[(grid > lo) & (grid < hi)], key=f))
    z = {"neck_base": 1.365, "bust": 1.195, "waist": pick(0.95, 1.08, lambda y: -girth(F, y)), "hip": pick(0.75, 0.90, lambda y: girth(F, y)),
         "waist_contract_z": 1.02, "hip_contract_z": 0.84}  # contract heights are approximate; waist/hip are the measured extremes
    bands = {"chest": (z["bust"] - 0.05, z["bust"] + 0.03), "waist": (z["waist"] - 0.04, z["waist"] + 0.04), "hip": (z["hip"] - 0.04, z["hip"] + 0.06)}
    vol = lambda V, r: float(np.mean([section_area(sl, V, y) for y in np.linspace(*r, 9)]))
    q = b.quads[b.groups["skin"][b.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    litres = lambda V: float(np.einsum("ij,ij->i", V[tri[:, 0]], np.cross(V[tri[:, 1]], V[tri[:, 2]])).sum() / 6 * 1000)
    w = lambda P: float(P[b.j("left_arm"), 0] - P[b.j("right_arm"), 0])
    nrm = lambda V: np.cross(V[b.quads[:, 2]] - V[b.quads[:, 0]], V[b.quads[:, 3]] - V[b.quads[:, 1]])
    n0, n1 = nrm(F), nrm(M)
    ext = b.groups["skin_exterior"][b.quads].all(1)
    cos = (n0 * n1).sum(1) / np.maximum(np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1), 1e-18)
    area = np.linalg.norm(n1, axis=1) / np.maximum(np.linalg.norm(n0, axis=1), 1e-18)
    left_leg = np.isin(b.dom, [b.j(f"left_{k}") for k in ("knee", "foot", "toe_base")])
    ex = npz["head_map"][npz["exact_head"]]
    pct = lambda new, old: round(100 * (new / old - 1), 2)
    report = {
        "band_volume_change_pct": {k: pct(vol(M, r), vol(F, r)) for k, r in bands.items()},
        "girth_cm": {k: [round(100 * girth(V, z[k]), 2) for V in (F, M)] for k in ("bust", "waist", "hip")},
        "girth_change_pct": {k: pct(girth(M, z[k]), girth(F, z[k])) for k in ("bust", "waist", "hip")},
        "shoulder_joint_width_cm": [round(100 * w(P), 2) for P in (J, JM)], "shoulder_joint_width_change_pct": pct(w(JM), w(J)),
        "total_volume_l": [round(litres(V), 2) for V in (F, M)], "stature_cm": [round(100 * float(V[:, 1].max()), 2) for V in (F, M)],
        "arm_abduction_deg": [round(float(np.degrees(np.arctan2(P[b.j("left_hand"), 0] - P[b.j("left_arm"), 0],
                                                               P[b.j("left_arm"), 1] - P[b.j("left_hand"), 1]))), 2) for P in (J, JM)],
        "max_displacement_mm": round(float(np.linalg.norm(delta, axis=1).max() * 1000), 1),
        "head_rigid_shift_mm": (to_blender(shift - [0, drop, 0]) * 1000).round(2).tolist(),
        "head_shape_max_change_mm": round(float(np.abs(delta[ex] - np.median(delta[ex], 0)).max() * 1000), 5),
        "flipped_skin_quads": int((cos[ext] < 0).sum()), "min_normal_cosine": round(float(cos[ext].min()), 3),
        "skin_quad_area_ratio_p0_1_p99_9": np.quantile(area[ext], [0.001, 0.999]).round(3).tolist(),
        "leg_vertices_crossing_midline": int((M[left_leg, 0] < 0).sum()),
        "largest_sliders": {names[i]: round(float(x[i]), 3) for i in np.argsort(-np.abs(x))[:8]}, "slider_norm_sigma": round(float(np.linalg.norm(x)), 2)}
    print(json.dumps(report, indent=1))

    B, X = to_blender(F), to_blender(M)
    base_dev = write_assets(src[".blend"], B, os.path.join(a.out, "gnm_mannequin_base"), "base")
    write_assets(src[".blend"], X, os.path.join(a.out, "gnm_mannequin_max"), "max_weight_shoulder")
    report["base_deviation_from_track_a_blend_mm"] = round(base_dev, 5)

    def plain(o):
        if isinstance(o, dict):
            return {k: plain(v) for k, v in o.items()}
        if isinstance(o, np.ndarray):
            return np.round(o.astype(float), 6).tolist()
        return round(float(o), 6) if isinstance(o, (float, np.floating)) else o
    slider = np.zeros(len(b.names))
    slider[sk], slider[bo] = x[:len(sk)] @ b.skel_map, x[len(sk):]
    doc = {"units": "metres", "axes": "Blender: +Z up, -Y front, +X subject-left", "vertex_count": len(F),
           "vertex_order": "GNM Body template order (identical in gnm_mannequin_*.blend; GLB splits vertices at UV seams)",
           "source_blend_sha256": sha(src[".blend"]), "landmark_heights_m": z,
           "presets": {"base": landmarks(b, sl, F, J, z), "max_weight_shoulder": landmarks(b, sl, M, JM, z)},
           "max_preset_report": report, "max_preset_identity_delta": dict(zip(b.names, slider.round(5).tolist())),
           "vertex_delta_max_minus_base": to_blender(delta)}
    with open(os.path.join(a.out, "mannequin_landmarks.json"), "w") as f:
        json.dump(plain(doc), f, separators=(",", ":"))
    np.savez_compressed(os.path.join(a.out, "mannequin_presets.npz"), base=B, max_weight_shoulder=X, quads=b.quads,
                        skin=b.groups["skin"], skin_exterior=b.groups["skin_exterior"], dominant_joint=b.dom,
                        skinning_weights=b.W.T.astype(np.float32), joint_names=np.array(b.joints),
                        joints_base=to_blender(J), joints_max=to_blender(JM))
    sk_q = b.quads[b.groups["skin"][b.quads].all(1)]
    im = [np.asarray(sheet([shade(V, sk_q, k, span=1.72, centre=(0, 0.82, 0))[0] for k in (0, 45, 90, 180)])) for V in (F, M)]
    from PIL import Image
    Image.fromarray(np.concatenate(im)).save(os.path.join(a.out, "presets_preview.png"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
