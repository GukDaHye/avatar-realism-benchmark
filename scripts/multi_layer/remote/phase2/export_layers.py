#!/usr/bin/env python3
"""Settled states -> textures, web meshes and plain GLBs of one case. Conversion path: numpy, scipy, Pillow, Warp. No Blender.

  export_layers.py --style untucked|tucked_in --gate1 <dir> --states <dir> --out <case dir>

Layers are cleared in wearing order: inner garment against the skin, outer garment against skin and the finished inner garment, once on the
simulation grid (.blend) and once on the web grid. Occlusion of a layer is baked with the other garment worn.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

import cloth as cl  # noqa: E402
import drape as dr  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import tee_pattern as tp  # noqa: E402
import trouser_pattern as tr  # noqa: E402

STATES = {"untucked": {"bottom": "bottom_on_body", "top": "top_untucked"}, "tucked_in": {"top": "top_tucked", "bottom": "bottom_over_tucked_top"}}  # wearing order
THICK = {"top": dr.TEE_T, "bottom": dr.BOTTOM_T}
SKIN = {"top": 0.0032, "bottom": 0.0032}
WEB_BASE = {"top": (2048, 97), "bottom": (3072, 94)}


class Export(dr.Bench):
    def __init__(self, a):
        super().__init__(a.gate1)
        self.a, self.cut = a, f"{a.gate1}/cutouts"
        self.P = {"top": self.patterns("top"), "bottom": self.patterns("bottom")}
        self.T = {k: [gr.constraints(p)[3] for p in v] for k, v in self.P.items()}
        self.skin = self.body("bottom")

    def patterns(self, layer):
        if layer == "bottom":
            return tr.build(1), tr.build(2)
        f, b = self.meta["top"]["front"], self.meta["top"]["back"]
        return tuple(tp.build(r, f["hem_width"] / f["chest_width"], b["chest_width"] / f["chest_width"]) for r in (1, 2))

    def outer_face(self, layer, level, X):
        """Closed volume of a finished layer, trims included."""
        P, T = self.P[layer][level], self.T[layer][level]
        h = THICK[layer] + (fi.trim_height(P) if layer == "bottom" else 0)
        V, F = gr.solid(X + gr.vertex_normals(X, T) * np.broadcast_to(h, len(X))[:, None], T)
        return cl.Collider(V, F, self.dev, 0.0)

    def cleared(self):
        """{layer: [web vertices, simulation vertices]} and the clearance log."""
        out, log, order = {}, {}, list(STATES[self.a.style])
        for i, k in enumerate(order):
            X1 = np.load(f"{self.a.states}/{STATES[self.a.style][k]}.npz")["vertices"]
            out[k] = [None, None]
            skin = dr.MIN_SKIN if self.a.style == "tucked_in" and k == "top" else SKIN[k]      # the pushed-in hem may lie at 2.5 mm
            for level, X in ((1, X1), (0, None)):
                P, T = self.P[k][level], self.T[k][level]
                X = gr.coarsen(P, self.P[k][1], out[k][1]) if X is None else X
                layers = [(self.skin, skin, None)]
                if i:
                    layers.append((self.outer_face(order[0], level, out[order[0]][level]), 0.0012 if level else 0.0010, None))
                out[k][level], log[f"{k}_{'sim' if level else 'web'}"] = fi.clear(X, T, layers, self.dev, k=3 if level else 6, normals=gr.vertex_normals(X, T), thick=THICK[k])
        if self.a.style == "tucked_in":
            # The blouse folds over the waistband rim: keep both faces of the tee off the trouser cloth itself, inner face, rim and outer face.
            for level in (1, 0):
                X, P, T = out["bottom"][level], self.P["bottom"][level], self.T["bottom"][level]
                h = np.broadcast_to(THICK["bottom"] + fi.trim_height(P), len(X))
                band = cl.Collider(*gr.shell(X, gr.vertex_normals(X, T), h, T), self.dev, 0.0)
                Y, Ty = out["top"][level], self.T["top"][level]
                out["top"][level], info = fi.clear(Y, Ty, [(band, 0.0008, None), (self.skin, dr.MIN_SKIN, None)], self.dev, k=4 if level else 8, normals=gr.vertex_normals(Y, Ty), thick=THICK["top"])
                info["max_move_mm"] = round(1000 * float(np.linalg.norm(out["top"][level] - Y, axis=1).max()), 2)
                log[f"top_from_trouser_cloth_{'sim' if level else 'web'}"] = info
        return out, log

    def photos(self):
        rgb = lambda n: np.asarray(Image.open(f"{self.cut}/{n}.png").convert("RGB")).astype(np.float32) / 255
        return rgb

    def textures(self, k, X):
        """Baked on the simulation grid, with the other garment around for the wide occlusion."""
        P, T = self.P[k][1], self.T[k][1]
        N = {q: gr.vertex_normals(X[q][1], self.T[q][1]) for q in X}
        other = next(q for q in X if q != k)
        out = lambda q: X[q][1] + N[q] * THICK[q]
        wide = np.minimum(fi.fold_ao(out(k), T, N[k], self.dev, 0.12), fi.fold_ao(out(k), T, N[k], self.dev, 0.12, others=[(out(other), self.T[other][1])]))
        fold = fi.fold_ao(out(k), T, N[k], self.dev, 0.035)
        rgb, pbr = self.photos(), self.presets[k]["pbr"]
        if k == "top":
            atlas = fi.Atlas(P, self.dev, fi.tee_layout(P))
            fr, bk = fi.photo_frame(self.meta["top"]["front"]), fi.photo_frame(self.meta["top"]["back"])
            t = fi.tee_textures(P, atlas, {"front": (rgb("top_front_delit_2k"), fr), "front_ink": (rgb("top_ink_mask_2k"), fr), "back": (rgb("top_back_delit_2k"), bk)}, wide, fold, pbr["sheen_weight"], pbr["roughness"])
            return atlas, {"base": t["base4k"], "base_web": t["base2k"], "orm": t["orm"], "sheen": t["sheen"]}
        atlas = fi.Atlas(P, self.dev, fi.trouser_layout(P))
        mask = {}
        for side in ("front", "back"):  # 14 px inside the outline: no edge light or backdrop
            m = rgb(f"bottom_{side}_mask_2k")[..., 0]
            if side == "front":
                m = np.maximum(m, 0) * (1 - rgb("bottom_front_waist_interior_mask_2k")[..., 0])
            small = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((m.shape[1] // 4, m.shape[0] // 4), Image.BOX)).astype(np.float32) / 255
            for _ in range(4):
                small = np.min([np.roll(small, s, a) for a in (0, 1) for s in (-1, 0, 1)], 0)
            for _ in range(3):
                small = sum(np.roll(small, s, a) for a in (0, 1) for s in (-1, 0, 1)) / 6
            m = np.asarray(Image.fromarray(small).resize((m.shape[1], m.shape[0]), Image.BILINEAR))
            mask[side] = np.repeat(np.clip(2 * m - 1, 0, 1)[..., None], 3, 2)
        t = fi.trouser_textures(P, atlas, {"front": rgb("bottom_front_shell_delit_2k"), "back": rgb("bottom_back_delit_2k")}, mask, wide, fold, pbr["roughness"])
        px = WEB_BASE[k][0]
        web = np.asarray(Image.fromarray(np.round(t["base"] * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)).astype(np.float32) / 255
        return atlas, {"base": t["base"], "base_web": web, "orm": t["orm"]}

    def layer(self, k, X):
        t0, o = time.time(), f"{self.a.out}/{k}"
        os.makedirs(f"{o}/textures", exist_ok=True)
        atlas, tex = self.textures(k, X)
        pbr, nm = self.presets[k]["pbr"], self.presets[k]["pbr"]["normal_map"]
        normal = Image.open(f"{self.a.gate1}/{nm['file']}").convert("RGB")
        half = np.asarray(normal.resize((1024, 1024), Image.BOX)).astype(np.float32) / 255
        px, q = WEB_BASE[k]
        im = {"base": (fi.jpeg(tex["base_web"], q), "image/jpeg"), "orm": (fi.jpeg(tex["orm"], 92), "image/jpeg"), "normal_cloth": (fi.jpeg(half, 92), "image/jpeg")}
        if k == "top":
            im["normal_rib"] = (fi.jpeg(fi.rib_tile(), 92), "image/jpeg")
            im["sheen"] = (fi.jpeg(np.repeat(tex["sheen"][::2, ::2, None], 3, 2) / pbr["sheen_weight"], 92), "image/jpeg")
        P0, P1 = self.P[k]
        n0 = gr.vertex_normals(X[k][0], self.T[k][0])
        trims = lambda level: fi.make_trims(self.P[k][level], X[k][level], gr.vertex_normals(X[k][level], self.T[k][level]), atlas.L, THICK[k]) if k == "bottom" else None
        parts = fi.web_parts(P0, X[k][0], n0, atlas, THICK[k], nm["tile_m"], trims(0))
        fi.write_glb(f"{o}/plain.glb", f"ml_{k}", parts, im, pbr)
        for n, a in tex.items():
            if n != "base_web":
                with open(f"{o}/textures/{n}.png", "wb") as f:
                    f.write(fi.png(a, compress_level=2))
        normal.save(f"{o}/textures/normal_cloth.png", compress_level=2)
        if k == "top":
            Image.fromarray(np.round(fi.rib_tile() * 255).astype(np.uint8)).save(f"{o}/textures/normal_rib.png")
        uv0, uv1 = [], []
        for n in P1["ids"]:
            u0, u1 = fi.to_px(atlas.L, n, P1["flat"][n]) / fi.TEX, P1["flat"][n] * [1, -1] / (fi.RIB_TILE if n == "rib" else nm["tile_m"])
            for lst, u in ((uv0, u0), (uv1, u1)):
                c = gr.corners(u).reshape(-1, 4, 2)
                lst.append((c if P1["sign"][n] > 0 else c[:, ::-1]) * [1, -1] + [0, 1])
        more = {}
        if k == "bottom":
            p, _, u, w, quads = trims(1)
            more = dict(trim_vertices=p, trim_quads=quads, trim_uv=u[quads] * [1, -1] + [0, 1], trim_uv1=w[quads] * [1, -1] + [0, 1])
        x0, y0, x1, y1 = atlas.L["_facing"]
        np.savez(f"{o}/author.npz", vertices=X[k][1], quads=P1["quads"], piece=P1["piece"], pieces=np.array(list(P1["ids"])), corner_uv=np.concatenate(uv0), corner_uv1=np.concatenate(uv1),
                 inside_rgb=tex["base"][(y0 + y1) // 2 * tex["base"].shape[0] // fi.TEX, (x0 + x1) // 2 * tex["base"].shape[0] // fi.TEX], **more)
        dens = {n: round(v["density"] * (px / fi.TEX) / 1000, 3) for n, v in atlas.L.items() if n[0] != "_"}
        return {"web_triangles": int(sum(len(p["tri"]) for p in parts.values())), "base_texture_px_web": px, "jpeg_quality": q, "texels_per_mm_web": dens, "bytes": {n: len(b) for n, (b, _) in im.items()}, "sec": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", required=True, choices=list(STATES))
    for k in ("gate1", "states", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    e = Export(a)
    X, log = e.cleared()
    for k in X:  # finished cloth for the next layer (Gate 3) and for motion
        n = STATES[a.style][k]
        np.savez_compressed(f"{a.states}/{n}_finished.npz", vertices=X[k][1], vertices_web=X[k][0], normals=gr.vertex_normals(X[k][1], e.T[k][1]), triangles=e.T[k][1], triangles_web=e.T[k][0], thickness_m=THICK[k])
    r = {"style": a.style, "clearance": log, "layers": {k: e.layer(k, X) for k in X}, "export_sec": 0, "loaded_modules": sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")})}
    # Where the print sits on the worn tee: the /verify close-up looks at it.
    P, f = e.P["top"][1], e.P["top"][1]["flat"]["front"]
    sel = (f[..., 1] > (-0.40 if a.style == "tucked_in" else -0.56)) & (f[..., 1] < -0.10) & (abs(f[..., 0]) < 0.17)
    r["lettering_xyz"] = X["top"][1][P["ids"]["front"][sel]].mean(0).round(4).tolist()
    r["export_sec"] = round(time.time() - t0, 2)
    json.dump(r, open(f"{a.out}/export.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "loaded_modules"}))


if __name__ == "__main__":
    main()
