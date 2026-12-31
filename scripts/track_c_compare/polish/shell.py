"""Occlusion baking and glTF writing shared by the tee and the outfit. numpy, Pillow, Warp.

A part is a dict: pos, nrm (metres, Blender axes), uv0 (texture layout, 0..1), uv1 (metres of cloth, the weave), tri, material."""
import io
import json
import struct

import common as co
import numpy as np
import warp as wp
from PIL import Image

AO_PX = 2048


@wp.kernel
def uv_face(mesh: wp.uint64, size: int, face: wp.array(dtype=int), bary: wp.array(dtype=wp.vec2), far: wp.array(dtype=float)):
    i = wp.tid()
    p = wp.vec3((float(i % size) + 0.5) / float(size), (float(i // size) + 0.5) / float(size), 0.0)
    q = wp.mesh_query_point_no_sign(mesh, p, 2.0)
    face[i] = -1
    if q.result:
        far[i] = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)) * float(size)
        face[i] = q.face
        bary[i] = wp.vec2(q.u, q.v)


@wp.kernel
def hemisphere(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), rays: int, near: float, wide: float, a_near: wp.array(dtype=float), a_wide: wp.array(dtype=float)):
    i = wp.tid()
    st = wp.rand_init(17, i)
    t = wp.normalize(wp.cross(n[i], wp.vec3(0.31, 0.77, 0.55)))
    b = wp.cross(n[i], t)
    s = float(0.0)
    w = float(0.0)
    for k in range(rays):
        u = (float(k) + wp.randf(st)) / float(rays)
        r, a = wp.sqrt(u), 6.2831853 * wp.randf(st)
        d = r * wp.cos(a) * t + r * wp.sin(a) * b + wp.sqrt(wp.max(0.0, 1.0 - u)) * n[i]
        q = wp.mesh_query_ray(mesh, p[i] + 6.0e-4 * n[i], d, wide)
        if q.result:
            w += 1.0 - q.t / wide
            s += wp.max(0.0, 1.0 - q.t / near)
    a_near[i] = 1.0 - s / float(rays)
    a_wide[i] = 1.0 - w / float(rays)


@wp.kernel
def escapes(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), rays: int, out: wp.array(dtype=int)):
    i = wp.tid()
    st = wp.rand_init(5, i)
    t = wp.normalize(wp.cross(n[i], wp.vec3(0.31, 0.77, 0.55)))
    b = wp.cross(n[i], t)
    for k in range(rays):
        c, a = (float(k) + wp.randf(st)) / float(rays), 6.2831853 * wp.randf(st)
        r = wp.sqrt(wp.max(0.0, 1.0 - c * c))
        q = wp.mesh_query_ray(mesh, p[i] + 6.0e-4 * n[i], r * wp.cos(a) * t + r * wp.sin(a) * b + c * n[i], 4.0)
        if not q.result:
            out[i] = 1
            break


def seen(parts, occluders, dev, rays=512):
    """Parts without the triangles nobody can see: at none of their corners nor the middle does any of 512 rays reach the open."""
    vec = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    o = np.cumsum([0] + [len(v) for v, _ in occluders])
    M = wp.Mesh(points=vec(np.concatenate([v for v, _ in occluders])), indices=wp.array(np.concatenate([t + k for (_, t), k in zip(occluders, o)]).astype(np.int32).ravel(), dtype=int, device=dev))
    res = []
    for p in parts:
        t = p["tri"]
        x, n = np.r_[p["pos"], p["pos"][t].mean(1)], np.r_[p["nrm"], p["nrm"][t].mean(1)]
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        e = wp.zeros(len(x), dtype=int, device=dev)
        wp.launch(escapes, len(x), [M.id, vec(x), vec(n), rays, e], device=dev)
        e = e.numpy() > 0
        keep = e[:len(p["pos"])][t].any(1) | e[len(p["pos"]):]
        if keep.any():
            res.append({**p, "tri": t[keep]})
    return res


def bake_ao(parts, occluders, dev, size=AO_PX, rays=384, near=0.015, wide=0.07, gain=1.35, floor=0.12, bleed=10):
    """Ray-traced hemisphere occlusion per texel from the dense mesh. parts: only those that own their texels. occluders: [(vertices, triangles)].
    wide: folds, lapel gap, waist; near: contact lines."""
    vec = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    ints = lambda q: wp.array(np.asarray(q, np.int32).ravel(), dtype=int, device=dev)
    off = np.cumsum([0] + [len(p["pos"]) for p in parts])
    P, N, U = (np.concatenate([p[k] for p in parts]) for k in ("pos", "nrm", "uv0"))
    F = np.concatenate([p["tri"] + o for p, o in zip(parts, off)])
    flat = wp.Mesh(points=vec(np.c_[U, np.zeros(len(U))]), indices=ints(F))
    n = size * size
    f, b, far = wp.zeros(n, dtype=int, device=dev), wp.zeros(n, dtype=wp.vec2, device=dev), wp.zeros(n, dtype=float, device=dev)
    wp.launch(uv_face, n, [flat.id, size], [f, b, far], device=dev)
    f, b, far = f.numpy(), b.numpy(), far.numpy()
    i = np.flatnonzero((f >= 0) & (far < bleed))
    w = np.c_[b[i], 1 - b[i].sum(1)][..., None]
    c = F[f[i]]
    p, m = (P[c] * w).sum(1), (N[c] * w).sum(1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    o = np.cumsum([0] + [len(v) for v, _ in occluders])
    M = wp.Mesh(points=vec(np.concatenate([v for v, _ in occluders])), indices=ints(np.concatenate([t + k for (_, t), k in zip(occluders, o)])))
    s, l = wp.zeros(len(i), dtype=float, device=dev), wp.zeros(len(i), dtype=float, device=dev)
    wp.launch(hemisphere, len(i), [M.id, vec(p), vec(m), rays, near, wide], [s, l], device=dev)
    a = np.clip(l.numpy() ** gain * np.sqrt(np.clip(s.numpy(), 0, 1)), floor, 1)
    A, K = np.zeros(n), np.zeros(n)
    A[i], K[i] = a, 1
    A, K = A.reshape(size, size), K.reshape(size, size)
    k = np.array([1, 4, 6, 4, 1]) / 16.0                                                     # ray noise only: 1 px sigma, never across the border of a piece
    for ax in (0, 1):
        A = sum(q * np.roll(A, j - 2, ax) for j, q in enumerate(k))
        K = sum(q * np.roll(K, j - 2, ax) for j, q in enumerate(k))
    out = np.where(K > 1e-3, A / np.maximum(K, 1e-3), 1.0)
    inside = np.zeros(n, bool)
    inside[i[far[i] < 0.5]] = True
    return out, inside.reshape(size, size)


def image(a, kind="png", q=95, colours=0):
    a = a if a.dtype == np.uint8 else np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
    b = io.BytesIO()
    im = Image.fromarray(a)
    if kind == "png":
        (im.quantize(colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) if colours else im).save(b, "PNG", optimize=True)
        return b.getvalue(), "image/png"
    im.save(b, "JPEG", quality=q, subsampling=0, optimize=True)
    return b.getvalue(), "image/jpeg"


def weave(kind):
    return {k: (open(f"{co.OUT}/weave/{kind}_{k}.png", "rb").read(), "image/png") for k in ("normal", "mr")}


def material(name, base=None, factor=None, ao=None, ao_strength=0.85, tile=None, repeat=1.0, normal_scale=1.0, sheen=None, sheen_tex=None, sheen_rough=0.80, rough=None, specular=0.4):
    """tile: weave name; its two maps repeat over TEXCOORD_1, base colour and occlusion lie un-repeated on TEXCOORD_0."""
    return {k: v for k, v in locals().items()}


def write(path, name, groups, materials, images, generator="track C polish"):
    """groups: {node name: [parts]}. images: {name: (bytes, mime)}. Blender axes in, glTF axes (Y up, +Z front) out."""
    blob, views, acc = bytearray(), [], []

    def view(b, target=None):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), **({"target": target} if target else {})})
        blob.extend(b)
        return len(views) - 1

    def accessor(a, kind, ct, target, mm=False):
        acc.append({"bufferView": view(a.tobytes(), target), "componentType": ct, "count": len(a), "type": kind, **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if mm else {})})
        return len(acc) - 1
    gl = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    used = np.concatenate([gl(p["pos"][np.unique(p["tri"])]) for g in groups.values() for p in g])
    shift = -(used.min(0) + used.max(0)) / 2
    f32 = lambda a: np.ascontiguousarray(a, np.float32)
    index, meshes = {m["name"]: k for k, m in enumerate(materials)}, []
    for n, parts in groups.items():
        prims = []
        for m in dict.fromkeys(p["material"] for p in parts):
            ps = [p for p in parts if p["material"] == m]
            off = np.cumsum([0] + [len(p["pos"]) for p in ps])
            P, N, U0, U1 = (np.concatenate([p[k] for p in ps]) for k in ("pos", "nrm", "uv0", "uv1"))
            T = np.concatenate([p["tri"] + o for p, o in zip(ps, off)])
            T = T[np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) > 1e-11]
            ids, inv = np.unique(T, return_inverse=True)
            P, N, U0, U1, T = P[ids], N[ids], U0[ids], U1[ids], inv.reshape(-1, 3)
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            prims.append({"attributes": {"POSITION": accessor(f32(gl(P) + shift), "VEC3", 5126, 34962, True), "NORMAL": accessor(f32(gl(N)), "VEC3", 5126, 34962),
                                         "TEXCOORD_0": accessor(f32(U0), "VEC2", 5126, 34962), "TEXCOORD_1": accessor(f32(U1), "VEC2", 5126, 34962)},
                          "indices": accessor(T.ravel().astype(np.uint32), "SCALAR", 5125, 34963), "material": index[m]})
        meshes.append({"name": n, "primitives": prims})
    names = list(images)
    tex = lambda n, uv=0, **kw: {"index": names.index(n), "texCoord": uv, **kw}
    mats = []
    for m in materials:
        pbr = {"metallicFactor": 0.0, "roughnessFactor": 1.0 if m["rough"] is None else m["rough"]}
        if m["base"]:
            pbr["baseColorTexture"] = tex(m["base"])
        if m["factor"] is not None:
            pbr["baseColorFactor"] = [*map(float, m["factor"]), 1.0]
        g = {"name": m["name"], "doubleSided": True, "pbrMetallicRoughness": pbr, "extensions": {"KHR_materials_specular": {"specularFactor": m["specular"]}}}
        if m["tile"]:
            rep = lambda: {"extensions": {"KHR_texture_transform": {"offset": [0.0, 0.0], "scale": [float(m["repeat"])] * 2}}}
            pbr["metallicRoughnessTexture"] = tex(m["tile"] + "_mr", 1, **rep())
            g["normalTexture"] = tex(m["tile"] + "_normal", 1, scale=m["normal_scale"], **rep())
        if m["ao"]:
            g["occlusionTexture"] = tex(m["ao"], strength=m["ao_strength"])
        if m["sheen"] is not None:
            g["extensions"]["KHR_materials_sheen"] = {"sheenColorFactor": list(m["sheen"]), "sheenRoughnessFactor": m["sheen_rough"], **({"sheenColorTexture": tex(m["sheen_tex"])} if m["sheen_tex"] else {})}
        mats.append(g)
    G = {"asset": {"version": "2.0", "generator": generator}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "children": list(range(1, len(meshes) + 1))}] + [{"name": m["name"], "mesh": k} for k, m in enumerate(meshes)],
         "meshes": meshes, "materials": mats, "textures": [{"source": i, "sampler": 0} for i in range(len(names))], "images": [{"name": n, "mimeType": images[n][1], "bufferView": view(images[n][0])} for n in names],
         "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "accessors": acc, "bufferViews": views, "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular", "KHR_texture_transform"]}
    blob.extend(b"\0" * (-len(blob) % 4))
    G["buffers"] = [{"byteLength": len(blob)}]
    j = json.dumps(G, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return {"shift_gltf_m": shift.tolist(), "triangles": {m["name"]: sum(acc[p["indices"]]["count"] // 3 for p in m["primitives"]) for m in meshes}, "image_bytes": {n: len(images[n][0]) for n in names}}
