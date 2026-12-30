#!/usr/bin/env python3
"""Settled Track C cloth -> avatar-free, centred, two-sided web GLB. H200, envs/warp, CPU only (Warp runs its kernels on the CPU).

  build_standalone.py --case outputs/track_c/mode2 --out <dir>/plain.glb     writes plain.glb and plain.json; Draco follows in draco_scene.mjs

Shell: outer face = settled sheet + 1.4 mm, inner face = settled sheet, rims at neck, cuffs and hem with their own normals (the hard
edge an Edge Split of 50 degrees gives). To stay below 40,000 triangles the inner face leaves out a few rows below the armholes, those where
the longer faces stay deepest inside the cloth; the same rows in front and back, so the side seams stay closed.
Reads settled.npz, convert.json and textures/ of the case only: no photo, no body.
"""
import argparse
import json
import os
import struct
import sys

if not os.environ.get("HOME", "").startswith("/home/higgs/garment-tee-bench"):
    raise SystemExit("source /home/higgs/garment-tee-bench/.env first")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "remote", "track_c"))
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

import finish as fi  # noqa: E402
import pattern as pt  # noqa: E402

KNIT = (64, 75)            # wales, courses in one 2048 px tile; same 32 px per wale as the 768 px tile of the Gate 2 file
INSIDE_L = 0.87            # L* of the inside cotton relative to the outside
INSIDE_REACH, INSIDE_FLOOR = 0.55, 0.22   # m, lowest occlusion factor
SHEEN_INSIDE = 0.12


def knit_2k(size=2048):
    """finish.jersey_tile at 2048 px: more loops per tile, so the repeat is 61 mm instead of 23 mm."""
    k = KNIT[0] / 24
    y, x = np.mgrid[0:size, 0:size] / size
    f = np.fft.fft2(np.random.default_rng(8).normal(0, 1, (size, size)))
    r = np.hypot(*np.meshgrid(np.fft.fftfreq(size) * size, np.fft.fftfreq(size) * size))
    wob = lambda c: (lambda a: a / a.std())(np.real(np.fft.ifft2(f * np.exp(-(r / (c * k)) ** 2))))
    u, v = x * KNIT[0] + 0.05 * wob(10), y * KNIT[1] + 0.07 * wob(14)
    fx = u % 1 - 0.5
    leg = np.sqrt(np.clip(1 - ((np.abs(fx) - 0.25) / 0.27) ** 2, 0, 1))
    return fi.tile_normal(leg * (0.55 + 0.45 * (0.5 + 0.5 * np.cos(2 * np.pi * (v - 0.9 * np.abs(fx))))) * (1 + 0.10 * wob(30)), 1.5)


def lstar(rgb):
    y = fi.to_linear(np.asarray(rgb, float)) @ [0.2126, 0.7152, 0.0722]
    return 116 * np.cbrt(y) - 16


def darker(rgb, factor):
    """Same hue, L* times factor (sRGB in, linear out)."""
    L = lstar(rgb)
    return fi.to_linear(np.asarray(rgb, float)) * ((L * factor + 16) / (L + 16)) ** 3


SKIP_ROWS = 8


def quiet_rows(P, X, N):
    """Rows (web grid) the inner face can do without: skipping must not lift the chord towards the outside. No two neighbours."""
    ns, cost = P["grid"]["ns"] // 2, {}
    for k in range(1, ns):
        cost[k] = -1.0
        for n in ("front", "back"):
            a = P["ids"][n][::2, ::2]
            u, d, m = X[a[k + 1]], X[a[k - 1]], X[a[k]]
            t = (np.linalg.norm(m - d, axis=1) / (np.linalg.norm(m - d, axis=1) + np.linalg.norm(u - m, axis=1)))[:, None]
            cost[k] = max(cost[k], float((((1 - t) * d + t * u - m) * N[a[k]]).sum(1).max()))
    out = []
    for k in sorted(cost, key=cost.get):
        if len(out) < SKIP_ROWS and not {k - 1, k + 1} & set(out):
            out.append(k)
    return sorted(out), round(max(cost[k] for k in out) * 1000, 3)


@wp.kernel
def above(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    q = wp.mesh_query_point_no_sign(mesh, p[wp.tid()], 0.01)
    out[wp.tid()] = -1.0
    if q.result:
        out[wp.tid()] = wp.dot(p[wp.tid()] - wp.mesh_eval_position(mesh, q.face, q.u, q.v), wp.mesh_eval_face_normal(mesh, q.face))


def poke_through(parts, k=5):
    """Share of the inner face that lies outside the outer face (it would show as grey patches), and by how much."""
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
    m = i + j <= k
    W = np.stack([i[m], j[m], k - i[m] - j[m]], 1) / k
    outer = [parts[n] for n in ("jersey", "rib")]
    V = lambda v: wp.array(v.astype(np.float32), dtype=wp.vec3, device="cpu")
    T = np.concatenate([outer[0]["tri"][outer[0]["sheet"]], outer[1]["tri"][outer[1]["sheet"]] + len(outer[0]["pos"])])   # without the rims: their faces look sideways
    mesh = wp.Mesh(points=V(np.concatenate([d["pos"] for d in outer])), indices=wp.array(T.ravel().astype(np.int32), dtype=int, device="cpu"))
    p = np.concatenate([np.einsum("sk,tkc->tsc", W, parts[n]["pos"][parts[n]["tri"]]).reshape(-1, 3) for n in ("jersey_inside", "rib_inside")])
    o = wp.zeros(len(p), dtype=float, device="cpu")
    wp.launch(above, len(p), [mesh.id, V(p)], [o], device="cpu")
    h = o.numpy()
    return {"samples": len(p), "outside_pct": round(100 * float((h > 1e-5).mean()), 4), "over_0.2_mm_pct": round(100 * float((h > 2e-4).mean()), 4), "worst_mm": round(max(float(h.max()), 0) * 1000, 3),
            "worst_places_m": np.unique(p[np.argsort(-h)[:400]].round(1), axis=0).tolist()[:12]}


def shell(P, X, N, L, skip):
    """Outer face, inner face and rims as four material parts."""
    g, parts = P["grid"], {k: [] for k in ("jersey", "rib", "jersey_inside", "rib_inside")}
    rims = {"front": 0, "back": 0, "sleeve_left": -1, "sleeve_right": -1, "rib": -1}
    tile = fi.JERSEY_TILE * np.array([KNIT[0] / 24, KNIT[1] / 28])
    fl = lambda v: v.reshape(-1, v.shape[-1])
    for n in fi.PIECES:
        a, flat, sg, mat = P["ids"][n][::2, ::2], P["flat"][n][::2, ::2], P["sign"][n], "rib" if n == "rib" else "jersey"
        uv0, uv1 = fi.to_px(L, n, flat) / fi.TEX, flat * [1, -1] / (fi.RIB_TILE if n == "rib" else tile)
        x, m = X[a], N[a]
        R, C = a.shape[0] - 1, a.shape[1] - 1
        idx = np.arange(a.size).reshape(a.shape)

        def quads(rows):
            i = idx[rows]
            return np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        turn = lambda q, s: q if s > 0 else q[:, ::-1]
        parts[mat].append((fl(x + fi.THICK * m), fl(m), fl(uv0), fl(uv1), turn(quads(np.arange(R + 1)), sg), fl(x)))
        rows = np.setdiff1d(np.arange(R + 1), skip) if n in ("front", "back") else np.arange(R + 1)
        parts[mat + "_inside"].append((fl(x), fl(-m), fl(uv0), fl(uv1), turn(quads(rows), -sg), fl(x)))
        r = rims[n] % (R + 1)
        o, i, k = x[r] + fi.THICK * m[r], x[r], np.arange(C)
        e = x[r] - x[r + 1 if r == 0 else r - 1]
        e -= (e * m[r]).sum(1, keepdims=True) * m[r]
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        q = np.stack([k, k + 1, k + C + 2, k + C + 1], 1)
        flip = (np.cross(o[1:] - o[:-1], i[:-1] - o[:-1]) * e[:-1]).sum() < 0
        parts[mat].append((np.r_[o, i], np.r_[e, e], np.r_[uv0[r], uv0[r]], np.r_[uv1[r], uv1[r]], turn(q, -1 if flip else 1), np.r_[o, i]))
    out = {}
    for mat, ps in parts.items():
        off = np.cumsum([0] + [len(p[0]) for p in ps])
        V, Nn, U0, U1 = (np.concatenate([p[k] for p in ps]) for k in range(4))
        Q = np.concatenate([p[4] + o for p, o in zip(ps, off)])
        F = np.concatenate([p[5] for p in ps])                                # diagonals follow the settled sheet, so both faces bend alike
        s = np.linalg.norm(F[Q[:, 0]] - F[Q[:, 2]], axis=1) <= np.linalg.norm(F[Q[:, 1]] - F[Q[:, 3]], axis=1)
        T = np.where(s[:, None, None], Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        out[mat] = dict(pos=V, nrm=Nn / np.linalg.norm(Nn, axis=1, keepdims=True), uv0=U0, uv1=U1, tri=T, sheet=np.repeat(np.concatenate([np.full(len(p[4]), k % 2 == 0) for k, p in enumerate(ps)]), 2) if not mat.endswith('inside') else None)
    return out


def write(path, parts, images, inside):
    blob, views, acc = bytearray(), [], []

    def view(b, target=None):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), **({"target": target} if target else {})})
        blob.extend(b)
        return len(views) - 1

    def accessor(a, kind, ct, target, mm=False):
        acc.append({"bufferView": view(a.tobytes(), target), "componentType": ct, "count": len(a), "type": kind, **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if mm else {})})
        return len(acc) - 1
    f32 = lambda a: a.astype(np.float32)
    prims = [{"attributes": {"POSITION": accessor(f32(d["pos"]), "VEC3", 5126, 34962, True), "NORMAL": accessor(f32(d["nrm"]), "VEC3", 5126, 34962),
                             "TEXCOORD_0": accessor(f32(d["uv0"]), "VEC2", 5126, 34962), "TEXCOORD_1": accessor(f32(d["uv1"]), "VEC2", 5126, 34962)},
              "indices": accessor(d["tri"].ravel().astype(np.uint32), "SCALAR", 5125, 34963), "material": k} for k, d in enumerate(parts.values())]
    names = list(images)
    tex = lambda n, uv=0, **kw: {"index": names.index(n), "texCoord": uv, **kw}
    mats = []
    for m in parts:
        inner, knit = m.endswith("_inside"), m.split("_")[0]
        orm = "tee_inside_orm" if inner else "tee_orm"
        sheen = {"sheenColorFactor": [SHEEN_INSIDE] * 3} if inner else {"sheenColorFactor": [fi.SHEEN] * 3, "sheenColorTexture": tex("tee_sheen")}
        base = {"baseColorFactor": [*map(float, inside), 1.0]} if inner else {"baseColorTexture": tex("tee_base_color")}
        mats.append({"name": f"tee_{m}", "doubleSided": True, "pbrMetallicRoughness": {**base, "metallicRoughnessTexture": tex(orm), "metallicFactor": 0.0, "roughnessFactor": 1.0},
                     "occlusionTexture": tex(orm, strength=1.0), "normalTexture": tex(f"tee_{knit}_normal", 1, scale=0.6 if inner else 0.9),
                     "extensions": {"KHR_materials_sheen": {**sheen, "sheenRoughnessFactor": 0.65}, "KHR_materials_specular": {"specularFactor": 0.4}}})
    g = {"asset": {"version": "2.0", "generator": "overfit-tee standalone packaging"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "overfit_tee"}],
         "meshes": [{"name": "overfit_tee", "primitives": prims}], "materials": mats, "textures": [{"source": i, "sampler": 0} for i in range(len(names))],
         "images": [{"name": n, "mimeType": images[n][1], "bufferView": view(images[n][0])} for n in names],
         "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "accessors": acc, "bufferViews": views,
         "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular"]}
    blob.extend(b"\0" * (-len(blob) % 4))
    g["buffers"] = [{"byteLength": len(blob)}]
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wp.config.quiet = True
    z = np.load(f"{a.case}/settled.npz")
    with open(f"{a.case}/convert.json") as f:
        info = json.load(f)
    P = pt.build(2, info["pattern_m"]["hem_ratio"])            # topology only; the graded shape comes from the file
    for n in fi.PIECES:
        if not np.array_equal(P["ids"][n], z[f"grid_{n}"]):
            raise SystemExit(f"pattern topology of {n} differs from settled.npz")
        P["flat"][n] = z[f"flat_{n}"]
    X, T = z["vertices"].astype(float), z["triangles"]
    N = pt.vertex_normals(X, T)
    skip, lift = quiet_rows(P, X, N)
    parts = shell(P, X, N, fi.layout(P), skip)
    poke = poke_through(parts)                                  # before the axes change
    for d in parts.values():                                    # Blender axes -> glTF: Y up, +Z front
        for k in ("pos", "nrm"):
            d[k] = np.stack([d[k][:, 0], d[k][:, 2], -d[k][:, 1]], 1)
    lo, hi = (f([f(d["pos"], 0) for d in parts.values()], 0) for f in (np.min, np.max))
    for d in parts.values():
        d["pos"] = d["pos"] - (lo + hi) / 2

    # Occlusion of the inside: the shirt itself is the only thing that shades it now that the body is gone.
    atlas = fi.Atlas(P, wp.get_device("cpu"))
    V = lambda v: wp.array(v.astype(np.float32), dtype=wp.vec3, device="cpu")
    mesh, o = wp.Mesh(points=V(X), indices=wp.array(T.ravel().astype(np.int32), dtype=int, device="cpu")), wp.zeros(len(X), dtype=float, device="cpu")
    wp.launch(fi.occlusion, len(X), [mesh.id, V(X), V(-N), 192, INSIDE_REACH], [o], device="cpu")
    ao, e = o.numpy().astype(float), np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    cnt = np.maximum(np.bincount(e.ravel(), minlength=len(X)), 1)
    for _ in range(8):
        ao = 0.5 * ao + 0.5 * (np.bincount(e[:, 0], ao[e[:, 1]], len(X)) + np.bincount(e[:, 1], ao[e[:, 0]], len(X))) / cnt
    img = np.clip(atlas.bake(ao, atlas.lookup(1024), 1024), INSIDE_FLOOR, 1)

    read = lambda n: open(f"{a.case}/textures/{n}.png", "rb").read()
    arr = lambda n: np.asarray(Image.open(f"{a.case}/textures/{n}.png")).astype(np.float32) / 255
    base, sheen = arr("tee_base_color_2k"), arr("tee_sheen_weight")
    s = fi.layout(P)["back"]
    cloth = np.median(base[int(s["y"]) + 200:int(s["y"]) + 600, int(s["x"]) + 150:int(s["x"]) + 550].reshape(-1, 3), 0)
    inside = darker(cloth, INSIDE_L)
    images = {"tee_base_color": (read("tee_base_color_2k"), "image/png"), "tee_orm": (fi.jpeg(arr("tee_orm"), 85), "image/jpeg"), "tee_jersey_normal": (fi.jpeg(knit_2k(), 78), "image/jpeg"),
              "tee_rib_normal": (fi.jpeg(fi.rib_tile(), 92), "image/jpeg"), "tee_sheen": (fi.jpeg(np.repeat(sheen[::2, ::2, None], 3, 2) / fi.SHEEN, 93), "image/jpeg"),
              "tee_inside_orm": (fi.jpeg(np.dstack([img, np.full_like(img, 0.87), 0 * img]), 92), "image/jpeg")}
    write(a.out, parts, images, inside)
    back = base[int(s["y"]):int(s["y"] + (s["hi"][1] - s["lo"][1]) * s["density"]), int(s["x"]):int(s["x"] + (s["hi"][0] - s["lo"][0]) * s["density"])]
    Lb, Lo, Li = lstar(back), float(lstar(cloth)), float(lstar(np.clip(fi.to_srgb(inside), 0, 1)))
    r = {"source_mesh": f"{a.case}/settled.npz", "triangles": {k: len(d["tri"]) for k, d in parts.items()}, "inner_rows_left_out": skip, "inner_chord_lift_max_mm": lift, "inside_poking_through": poke, "triangles_total": int(sum(len(d["tri"]) for d in parts.values())),
         "removed_offset_m": ((lo + hi) / 2).round(6).tolist(), "albedo_white_srgb_max": round(float(base.max()), 4), "albedo_white_srgb_p50": round(float(np.median(base.max(2))), 4),
         "exterior_cotton_L": round(Lo, 2), "interior_cotton_L": round(Li, 2), "interior_darker_pct": round(100 * (1 - Li / Lo), 2),
         "interior_occlusion_p5_p50_p95": [round(float(q), 3) for q in np.percentile(np.clip(ao, INSIDE_FLOOR, 1), [5, 50, 95])],
         "back_panel_dark_ink_pct": round(100 * float((Lb < 60).mean()), 4), "back_panel_min_L": round(float(Lb.min()), 2), "texture_bytes": {k: len(v[0]) for k, v in images.items()}}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
