"""Web form of the tee: render vertices bound to the welded web grid, GLB reading and extension. numpy only."""
import json
import struct

import numpy as np

import finish as fi
from motion import vertex_normals

YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # Blender -> glTF
OUTER, INNER, RIM_OUTER, RIM_INNER = 0, 1, 2, 3


def parts(P0, L):
    """Layout of Track C's web mesh (outer layer, turned-in facing, rim) as references into the welded grid.
    Per material: ref (vertex, kind, neighbour that gives the rim direction, 0), uv0, uv1, tri."""
    out, g = {"jersey": [], "rib": []}, P0["grid"]
    facing = {"front": [(0, 8, 0, g["nx"]), (g["ns"] + g["na"] - 5, g["ns"] + g["na"], g["nsh"] - 2, g["nx"] - g["nsh"] + 2)], "rib": [(0, g["nr"], 0, None)], "sleeve_left": [(3, g["nl"], 0, None)]}
    facing["back"], facing["sleeve_right"] = facing["front"], facing["sleeve_left"]
    rims = {"front": 0, "back": 0, "sleeve_left": -1, "sleeve_right": -1, "rib": -1}
    ref = lambda v, kind, adj=None: np.stack([v, np.full(len(v), kind), v if adj is None else adj, 0 * v], 1)
    for n in fi.PIECES:
        a, sg, mat = P0["ids"][n], P0["sign"][n], "rib" if n == "rib" else "jersey"
        uv0, uv1 = fi.to_px(L, n, P0["flat"][n]) / fi.TEX, P0["flat"][n] * [1, -1] / (fi.RIB_TILE if n == "rib" else fi.JERSEY_TILE)
        idx, R, C = np.arange(a.size).reshape(a.shape), a.shape[0] - 1, a.shape[1] - 1
        quad = lambda r0, r1, c0, c1: np.stack([idx[r0:r1, c0:c1], idx[r0:r1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0:c1]], -1).reshape(-1, 4)
        fl, along = lambda v: v.reshape(-1, v.shape[-1]), np.tile(np.linspace(0, 1, C + 1), R + 1)
        q = quad(0, R, 0, C)
        out[mat].append((ref(a.ravel(), OUTER), fl(uv0), fl(uv1), q if sg > 0 else q[:, ::-1]))
        for r0, r1, c0, c1 in facing[n]:
            q = quad(r0, r1, c0, C if c1 is None else c1)
            opening = rims[n] % (R + 1) if (n not in ("front", "back") or r0 == 0) else R
            col = np.clip(0.80 - 0.030 * np.abs(np.arange(R + 1) - opening)[:, None].repeat(C + 1, 1), 0.55, 1).ravel()
            use = np.unique(q)
            m = np.zeros(a.size, int)
            m[use] = np.arange(len(use))
            out[mat].append((ref(a.ravel()[use], INNER), fi.facing_uv(col, along)[use], fl(uv1)[use], m[q[:, ::-1] if sg > 0 else q]))
        r, k = rims[n] % (R + 1), np.arange(C)
        adj, q = a[r + 1 if r == 0 else r - 1], np.stack([k, k + 1, k + 1 + C + 1, k + C + 1], 1)
        out[mat].append((np.r_[ref(a[r], RIM_OUTER, adj), ref(a[r], RIM_INNER, adj)], fi.facing_uv(np.repeat([0.97, 0.85], C + 1), np.tile(along[:C + 1], 2)), np.r_[uv1[r], uv1[r]], q))
    res = {}
    for mat, ps in out.items():
        off, acc = 0, [[] for _ in range(4)]
        for p in ps:
            for k in range(3):
                acc[k].append(p[k])
            acc[3].append(p[3] + off)
            off += len(p[0])
        res[mat] = dict(zip(("ref", "uv0", "uv1", "quad"), map(np.concatenate, acc)))
    return res


def place(ref, x, n):
    """Positions and shading normals of render vertices from welded positions x and welded normals n. The JS cache player does the same."""
    v, kind, adj = ref[:, 0], ref[:, 1], ref[:, 2]
    e = x[v] - x[adj]
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    pos = x[v] + fi.THICK * n[v] * np.isin(kind, (OUTER, RIM_OUTER))[:, None]
    return pos, np.where((kind == OUTER)[:, None], n[v], np.where((kind == INNER)[:, None], -n[v], e))


def build(P0, L, x, T0):
    """Parts ready for finish.write_glb at the shape x."""
    n, res = vertex_normals(x, T0), parts(P0, L)
    for d in res.values():
        d["pos"], d["nrm"] = place(d["ref"], x, n)
        Q, p = d.pop("quad"), d["pos"]
        s = (np.linalg.norm(p[Q[:, 0]] - p[Q[:, 2]], axis=1) <= np.linalg.norm(p[Q[:, 1]] - p[Q[:, 3]], axis=1))[:, None, None]
        t = np.where(s, Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        fn, want = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), d["nrm"][t].sum(1)
        flip = ((fn * want).sum(1) < 0) & (d["ref"][t[:, 0], 1] >= RIM_OUTER)       # rims have no fixed winding in the layout
        t[flip] = t[flip][:, ::-1]
        d["tri"] = t
    return res


def read_glb(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), bytearray(b[28 + n:])


def images(path):
    j, blob = read_glb(path)
    out = {}
    for im in j["images"]:
        v = j["bufferViews"][im["bufferView"]]
        o = v.get("byteOffset", 0)
        out[im["name"]] = (bytes(blob[o:o + v["byteLength"]]), im["mimeType"])
    return out


class Glb:
    """Adds attributes, skin and clip to an existing GLB."""

    def __init__(self, path):
        self.j, self.blob = read_glb(path)
        self.blob = self.blob[:self.j["buffers"][0]["byteLength"]]

    def add(self, a, kind, target=None, bounds=False):
        a = np.ascontiguousarray(a)
        self.blob += b"\0" * (-len(self.blob) % 4)
        self.j["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": a.nbytes, **({"target": target} if target else {})})
        self.blob += a.tobytes()
        d = {"bufferView": len(self.j["bufferViews"]) - 1, "componentType": {"float32": 5126, "uint16": 5123, "uint32": 5125, "uint8": 5121}[a.dtype.name], "count": len(a), "type": kind}
        if bounds:
            q = a.reshape(len(a), -1)
            d["min"], d["max"] = q.min(0).tolist(), q.max(0).tolist()
        self.j["accessors"].append(d)
        return len(self.j["accessors"]) - 1

    def positions(self, prim):
        a = self.j["accessors"][prim["attributes"]["POSITION"]]
        v = self.j["bufferViews"][a["bufferView"]]
        return np.frombuffer(bytes(self.blob), np.float32, a["count"] * 3, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 3)

    def skeleton(self, names, parents, rest, G, P, times, clip):
        """Joint nodes with an animation. rest (n, 3), G (frames, n, 3, 3), P (frames, n, 3): world rotation and position, Blender axes. Returns the first node index."""
        from scipy.spatial.transform import Rotation
        j, n, base = self.j, len(names), len(self.j["nodes"])
        nodes = [{"name": names[i], "translation": (YUP @ (rest[i] - (rest[parents[i]] if parents[i] >= 0 else 0))).tolist()} for i in range(n)]
        t_acc, ch, sm = self.add(np.asarray(times, np.float32), "SCALAR", bounds=True), [], []
        for i in range(n):
            p = parents[i]
            R = G[:, i] if p < 0 else np.swapaxes(G[:, p], 1, 2) @ G[:, i]
            tr = P[:, i] if p < 0 else np.einsum("fba,fb->fa", G[:, p], P[:, i] - P[:, p])
            q = Rotation.from_matrix(YUP @ R @ YUP.T).as_quat()
            for k in range(1, len(q)):
                q[k] *= 1 if q[k] @ q[k - 1] >= 0 else -1
            tr = tr @ YUP.T
            for path, val, kind, d in (("rotation", q, "VEC4", [0, 0, 0, 1.0]), ("translation", tr, "VEC3", nodes[i]["translation"])):
                if np.abs(val - np.array(d)).max() > 1e-6:
                    sm.append({"input": t_acc, "output": self.add(val.astype(np.float32), kind), "interpolation": "LINEAR"})
                    ch.append({"sampler": len(sm) - 1, "target": {"node": base + i, "path": path}})
            if p >= 0:
                nodes[p].setdefault("children", []).append(base + i)
        j["nodes"] += nodes
        j["scenes"][0]["nodes"] += [base + i for i in range(n) if parents[i] < 0]
        ib = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
        ib[:, 3, :3] = -(rest @ YUP.T)
        j["skins"] = [{"joints": [base + i for i in range(n)], "inverseBindMatrices": self.add(ib.reshape(-1, 16), "MAT4"), "skeleton": base}]
        j["animations"] = [{"name": clip, "channels": ch, "samplers": sm}]
        return base

    def moving_ao(self, strength=0.4):
        """The occlusion map is baked at F00; on moving cloth its armpit shadows turn into dark smudges on the sleeve."""
        for m in self.j["materials"]:
            if "occlusionTexture" in m:
                m["occlusionTexture"]["strength"] = strength

    def save(self, path):
        self.blob += b"\0" * (-len(self.blob) % 4)
        self.j["buffers"] = [{"byteLength": len(self.blob)}]
        t = json.dumps(self.j, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(self.blob)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(self.blob), 0x004E4942) + self.blob)
