"""GLB files without a library: read accessors, add attributes, skin and clip. numpy only."""
import json
import struct

import numpy as np

YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # Blender -> glTF: v @ YUP.T, back: v @ YUP
KIND = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path):
        with open(path, "rb") as f:
            b = f.read()
        n = struct.unpack("<I", b[12:16])[0]
        self.j, self.blob = json.loads(b[20:20 + n]), bytearray(b[28 + n:])
        self.blob = self.blob[:self.j["buffers"][0]["byteLength"]]

    def read(self, i):
        a = self.j["accessors"][i]
        v, w = self.j["bufferViews"][a["bufferView"]], WIDTH[a["type"]]
        t, o, n = np.dtype(KIND[a["componentType"]]), v.get("byteOffset", 0) + a.get("byteOffset", 0), a["count"]
        step = v.get("byteStride") or t.itemsize * w
        if step != t.itemsize * w:                                                           # interleaved
            raw = np.frombuffer(self.blob, np.uint8, step * (n - 1) + t.itemsize * w, o)
            return raw[np.arange(n)[:, None] * step + np.arange(t.itemsize * w)].copy().view(t).reshape(-1, w)
        x = np.frombuffer(bytes(self.blob[o:o + n * w * t.itemsize]), t)
        return x.reshape(-1, w).copy() if w > 1 else x.copy()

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

    def replace_positions(self, prim, pos, nrm):
        """Blender axes in."""
        A = prim["attributes"]
        A["POSITION"] = self.add((pos @ YUP.T).astype(np.float32), "VEC3", 34962, True)
        A["NORMAL"] = self.add((nrm @ YUP.T).astype(np.float32), "VEC3", 34962)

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
        """The occlusion map is baked at F00; on moving cloth its armpit shadows turn into dark smudges."""
        for m in self.j["materials"]:
            if "occlusionTexture" in m:
                m["occlusionTexture"]["strength"] = strength

    def save(self, path):
        """Writes only buffer views that are still used."""
        j = self.j
        used = {a["bufferView"] for a in self.live()} | {im["bufferView"] for im in j.get("images", [])}
        new, blob, views = {}, bytearray(), []
        for i in sorted(used):
            v = dict(j["bufferViews"][i])
            o = v.get("byteOffset", 0)
            blob += b"\0" * (-len(blob) % 4)
            v["byteOffset"], new[i] = len(blob), len(views)
            blob += self.blob[o:o + v["byteLength"]]
            views.append(v)
        out = json.loads(json.dumps(j))
        for a in out["accessors"]:
            a["bufferView"] = new.get(a["bufferView"], 0)
        for im in out.get("images", []):
            im["bufferView"] = new[im["bufferView"]]
        blob += b"\0" * (-len(blob) % 4)
        out["bufferViews"], out["buffers"] = views, [{"byteLength": len(blob)}]
        t = json.dumps(out, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(blob)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(blob), 0x004E4942) + blob)

    def live(self):
        """Drops accessors nobody refers to and renumbers the rest."""
        j, use = self.j, []

        def visit(fn):
            for me in j["meshes"]:
                for p in me["primitives"]:
                    p["indices"] = fn(p["indices"])
                    for k in p["attributes"]:
                        p["attributes"][k] = fn(p["attributes"][k])
            for s in j.get("skins", []):
                s["inverseBindMatrices"] = fn(s["inverseBindMatrices"])
            for a in j.get("animations", []):
                for s in a["samplers"]:
                    s["input"], s["output"] = fn(s["input"]), fn(s["output"])
        visit(lambda i: (use.append(i), i)[1])
        keep = sorted(set(use))
        new = {o: i for i, o in enumerate(keep)}
        visit(lambda i: new[i])
        j["accessors"] = [j["accessors"][i] for i in keep]
        return j["accessors"]
