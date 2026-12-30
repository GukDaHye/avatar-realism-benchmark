#!/usr/bin/env python3
"""One standalone GLB from the three Gate 3 Case 3B garments (no body), and the mask file for the packaged slot GLBs. envs/warp python, under gpu_lock_h200.sh.

  combine.py --out <dir>     -> plain_combined.glb (before Draco), combine.json

Left out: tee and trouser triangles that the Gate 3 masks call covered (tucked hem, cloth under the blazer) AND that no camera between -50 and +60
degrees elevation can see. The second test is needed because the Gate 3 masks count the body as an occluder and this file has none, so one can look
into the collar. Without the elevation limit nearly nothing could go: straight up a trouser leg one sees the tucked hem.
"""
import argparse
import io
import json
import os
import subprocess
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "remote")
sys.path[:0] = [os.path.join(R, "phase3"), R]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import glb as gl  # noqa: E402

GB = ml_guard.GB
SRC = f"{GB}/outputs/gate3/gate3_3layer_tucked_in"
LAYERS = ("top", "bottom", "jacket")
MARGIN, TEX, ELEVATION, ORBIT = 0.012, 2048, (-50, 60), (-30, 45)                               # ORBIT: limits of the preview page


@wp.kernel
def escapes(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), out: wp.array(dtype=int)):
    i = wp.tid()
    for k in range(d.shape[0]):
        if not wp.mesh_query_ray(mesh, p[i], d[k], 5.0).result:
            out[i] = 1
            return


@wp.kernel
def first_hit(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), out: wp.array(dtype=int)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, o[i], d[i], 10.0)
    out[i] = wp.where(q.result, q.face, -1)


def sphere(n):
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def triangles(g):
    V, F, o = [], [], 0
    for me in g.j["meshes"]:
        for p in me["primitives"]:
            v = g.read(p["attributes"]["POSITION"])
            V.append(v), F.append(g.read(p["indices"]).reshape(-1, 3).astype(np.int64) + o)
            o += len(v)
    return np.concatenate(V), np.concatenate(F)


def covered(T):
    """Triangles of the Gate 3 masks that another GARMENT covers, in the order of the merged list."""
    rules, out = json.load(open(f"{SRC}/occlusion_masks_3b.json"))["layers"], {}
    for n, (_, t) in T.items():
        m, r = np.zeros(len(t), bool), rules.get(n, {})
        if r:
            assert r["web_triangle_count"] == len(t), n
            mid = T[n][0][t].mean(1)
            assert all(np.linalg.norm(mid[i] - p) < 1e-3 for i, p in r["web_probes"]), n
        for by, h in r.get("hidden_by", {}).items():
            for a, k in h["web_triangle_ranges"] if by in LAYERS else []:
                m[a:a + k] = True
        out[n] = m
    return out


def unseen(V, F, dev):
    vec = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    mesh = wp.Mesh(points=vec(V), indices=wp.array(F.astype(np.int32).ravel(), dtype=int, device=dev))
    c = V[F]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    D = sphere(3000)
    el = np.degrees(np.arcsin(D[:, 1]))
    D = D[(el >= ELEVATION[0]) & (el <= ELEVATION[1])]
    W = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / np.array([[3], [6], [6], [6]])
    seen = np.zeros(len(F), bool)
    for s in (-3e-4, 3e-4):
        for w in W:
            o = wp.zeros(len(F), dtype=int, device=dev)
            wp.launch(escapes, len(F), [mesh.id, vec(np.einsum("k,tkc->tc", w, c) + s * n), vec(D)], [o], device=dev)
            seen |= o.numpy() > 0
    mid = c.mean(1)
    return ~seen & (cKDTree(mid[seen]).query(mid)[0] > MARGIN), mesh, len(D) * 8


def looked_at(V, mesh, gone, dev, limits, cams=600, rays=20_000):
    """Independent check from outside with a perspective camera: how often it would have hit a triangle that was left out."""
    rng, mid, n, hit = np.random.default_rng(3), (V.min(0) + V.max(0)) / 2, 0, 0
    vec = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    for _ in range(cams):
        e, a = np.radians(rng.uniform(*limits)), rng.uniform(0, 2 * np.pi)
        o = mid + np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]) * rng.uniform(1.0, 4.0)
        d = V[rng.integers(0, len(V), rays)] + rng.normal(0, 0.01, (rays, 3)) - o
        h = wp.zeros(rays, dtype=int, device=dev)
        wp.launch(first_hit, rays, [mesh.id, vec(np.tile(o, (rays, 1))), vec(d / np.linalg.norm(d, axis=1, keepdims=True))], [h], device=dev)
        h = h.numpy()
        hit += int((h >= 0).sum())
        n += int(gone[h[h >= 0]].sum())
    return dict(elevation_deg=limits, distance_m=[1.0, 4.0], cameras=cams, rays_on_cloth=hit, hits_on_left_out_triangles=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    G = {}
    for n in LAYERS:
        f = f"{a.out}/decoded_{n}.glb"
        subprocess.run([f"{GB}/tools/bin/draco-glb", "decode", f"{SRC}/case3b_{n}.glb", f], check=True, stdout=subprocess.DEVNULL)
        G[n] = gl.Glb(f)
        os.remove(f)
    T = {n: triangles(g) for n, g in G.items()}
    V = np.concatenate([v for v, _ in T.values()])
    off = np.cumsum([0] + [len(v) for v, _ in T.values()])
    F = np.concatenate([t + o for (_, t), o in zip(T.values(), off)])
    layer = np.repeat(np.arange(3), [len(t) for _, t in T.values()])
    dev = wp.get_preferred_device()
    cover = covered(T)
    gone, mesh, rays = unseen(V, F, dev)
    gone &= np.concatenate([cover[n] for n in LAYERS])
    check = {"page_orbit": looked_at(V, mesh, gone, dev, ORBIT), "any_direction": looked_at(V, mesh, gone, dev, (-90, 90))}
    used = V[np.unique(F[~gone])]
    shift = -(used.min(0) + used.max(0)) / 2

    out = gl.Glb.__new__(gl.Glb)
    out.blob = bytearray()
    out.j = {"asset": {"version": "2.0", "generator": "multi-layer packaging"}, "scene": 0, "scenes": [{"name": "outfit_3layer", "nodes": [0]}], "nodes": [{"name": "outfit_3layer_combined", "children": [1, 2, 3]}],
             "meshes": [], "materials": [], "textures": [], "images": [], "samplers": [], "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}], "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular"]}
    J, info, t0 = out.j, {}, 0
    for n, g in G.items():
        ti, si = len(J["textures"]), len(J["samplers"])
        J["samplers"] += g.j["samplers"]
        img = len(J["images"])
        for im in g.j["images"]:
            b = g.j["bufferViews"][im["bufferView"]]
            raw = bytes(g.blob[b.get("byteOffset", 0):b.get("byteOffset", 0) + b["byteLength"]])
            P = Image.open(io.BytesIO(raw))
            was = P.size
            if max(P.size) > TEX:                                                            # 2K limit of the package; everything else is copied byte by byte
                q = io.BytesIO()
                P.convert("RGB").resize((TEX, TEX), Image.LANCZOS).save(q, "JPEG", quality=97, subsampling=0)
                raw = q.getvalue()
            out.blob += b"\0" * (-len(out.blob) % 4)
            J["bufferViews"].append({"buffer": 0, "byteOffset": len(out.blob), "byteLength": len(raw)})
            out.blob += raw
            J["images"].append({"name": im["name"], "mimeType": im["mimeType"], "bufferView": len(J["bufferViews"]) - 1})
            info.setdefault("textures", {})[im["name"]] = dict(source_px=was[0], px=min(was[0], TEX), bytes=len(raw))
        J["textures"] += [{"source": t["source"] + img, "sampler": t["sampler"] + si} for t in g.j["textures"]]

        def move(o):                                                                         # texture indices anywhere in a material
            return {k: (move({**v, "index": v["index"] + ti}) if "index" in v else move(v)) if isinstance(v, dict) else v for k, v in o.items()}
        mi = len(J["materials"])
        J["materials"] += [{**move(m), "doubleSided": True} for m in g.j["materials"]]
        prims = []
        for p in [p for me in g.j["meshes"] for p in me["primitives"]]:
            t = g.read(p["indices"]).reshape(-1, 3).astype(np.int64)
            keep = t[~gone[t0:t0 + len(t)]]
            t0 += len(t)
            if not len(keep):
                continue
            ids, new = np.unique(keep, return_inverse=True)
            at = {}
            for k, i in p["attributes"].items():
                x = g.read(i)[ids].astype(np.float32)
                at[k] = out.add(x + shift.astype(np.float32) if k == "POSITION" else x, "VEC3" if x.shape[1] == 3 else "VEC2", 34962, k == "POSITION")
            prims.append({"attributes": at, "indices": out.add(new.reshape(-1).astype(np.uint32), "SCALAR", 34963), "material": p["material"] + mi})
        J["meshes"].append({"name": f"ml_{n}", "primitives": prims})
        J["nodes"].append({"name": f"ml_{n}", "mesh": len(J["meshes"]) - 1})
        i = LAYERS.index(n)
        info[n] = dict(source_triangles=int((layer == i).sum()), left_out=int((gone & (layer == i)).sum()), triangles=int((~gone & (layer == i)).sum()), covered_in_gate3=int(cover[n].sum()))
    out.save(f"{a.out}/plain_combined.glb")
    info.update(shift_m=shift.tolist(), size_m=(used.max(0) - used.min(0)).tolist(), rays_per_triangle=rays, unseen_from_elevation_deg=ELEVATION, keep_margin_m=MARGIN, outside_check=check)
    json.dump(info, open(f"{a.out}/combine.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
