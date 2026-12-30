#!/usr/bin/env python3
"""Shell + colour source -> texture atlas, web GLB (plain, before Draco) and the arrays for the .blend. trellis2 env, no Blender here.

  finish.py --mode mode1 --shell outputs/track_a/shell --out <dir>
  finish.py --mode mode2 ... --meta tee_meta.json --front front_delit_2k.png --front-mask .. --back back_delit_2k.png --back-mask ..

Mode 1 keeps the colours TRELLIS.2 made for BOTH sides; the only change is one global Lab calibration for front and back together.
Mode 2 replaces them by the two de-lit photos, placed by their outlines, with the last 20 mm at every seam fading into plain cloth."""
import argparse
import io
import json
import os
import re
import struct
import sys
import time

T0 = time.time()
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates  # noqa: E402

OPENED = []
sys.addaudithook(lambda e, a: OPENED.append(str(a[0])) if e == "open" and re.search(r"(lettering_back|back_delit|back_cutout|back_mask|inferred_back)", str(a[0]), re.I) else None)

W, HT = 3584, 2560      # base colour atlas
HEIGHT = 0.690          # metres of cloth, collar top to hem (build_shell.py)
FABRIC = 0.8431         # sRGB of the cloth (Gate 1); headroom below 0.88 for JPEG overshoots next to ink
CLIP = 0.860
SHEEN, SHEEN_ROUGH, SPEC, ROUGH = 0.30, 0.65, 0.20, 0.84
TILE = 0.0225           # metres per normal-map tile
RIM, FOLD = 0.0014, 0.008


def lab(x):
    return cv2.cvtColor(np.float32(x), cv2.COLOR_RGB2LAB)


def rgb(x):
    return np.clip(cv2.cvtColor(np.float32(x), cv2.COLOR_LAB2RGB), 0, 1)


class Atlas:
    """Front island at 2,440 px per garment height, back island smaller: it carries no lettering."""

    def __init__(self, uvp):
        f, b = (uvp[i][~np.isnan(uvp[i, :, 0])] for i in (0, 1))
        H = np.ptp(f[:, 1])
        self.k = [2440 / np.ptp(f[:, 1]), 0.0]  # pixels per metre of cloth
        x0 = 40
        self.o = [(f[:, 0].min(), max(f[:, 1].max(), b[:, 1].max()), x0, 50)]
        right = x0 + np.ptp(f[:, 0]) * self.k[0] + 60
        self.k[1] = (W - 40 - right) / np.ptp(b[:, 0])
        self.o.append((b[:, 0].max(), b[:, 1].max(), right, 50))
        self.H = H

    def px(self, i, p):
        x0, z0, ox, oy = self.o[i]
        sx = 1 if i == 0 else -1  # the back is laid out as seen from behind
        return np.stack([ox + (p[..., 0] - x0) * sx * self.k[i], oy + (z0 - p[..., 1]) * self.k[i]], -1)

    def uv(self, i, p):
        return self.px(i, p) / [W, HT]

    def grid(self, i, d):
        """Raw picture coordinates (x right, z up, front view) of every texel of island i, through the mesh."""
        q = [splat(self, d, np.nan_to_num(d["xz"][i, :, c]), (W, HT), only=i) for c in (0, 1)]
        return q[0], q[1]


def island_masks(at, d):
    out = []
    for i in (0, 1):
        m = np.zeros((HT, W), np.uint8)
        for t in at.px(i, d["uvp"][i][d["coarse_f"][d["coarse_panel"] == i]]):
            cv2.fillConvexPoly(m, np.round(t * 16).astype(np.int32), 1, shift=4)
        out.append(m > 0)
    return out


def native(at, shell, d):
    z = np.load(f"{shell}/maps.npz")
    imgs = []
    for i, k in enumerate(("front", "back")):
        x, h = at.grid(i, d)
        src = z[k].astype(np.float32)
        PX = src.shape[0]
        imgs.append(np.stack([map_coordinates(src[..., c], [(0.5 - h) * PX - 0.5, (x + 0.5) * PX - 0.5], order=1, mode="nearest") for c in range(3)], -1))
    return imgs


def photo(at, i, path, mask, meta, d):
    """De-lit photo laid on the FLAT panel with one uniform scale (a print sits on flat cloth, so folds must not stretch it).
    Vertical: collar top to hem. Horizontal: centre line. Cloth that the photo does not show takes the plain cloth colour."""
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    m = np.asarray(Image.open(mask).convert("L")) > 127
    m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    plain = np.median(im[m], 0)
    px_m = (meta["bbox_photo_px"][3] - meta["bbox_photo_px"][1]) * meta["canvas"]["scale"] / HEIGHT
    w = np.clip(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) / (0.012 * px_m), 0, 1)
    ink = cv2.dilate((im.mean(2) < 0.8 * plain.mean()).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    w = np.where(ink & m, 1, w)[..., None]
    im = im * w + plain * (1 - w)
    s, t = meta["canvas"]["scale"], np.array(meta["canvas"]["translate"])
    b = np.array(meta["bbox_photo_px"]) * s + np.r_[t, t]
    U = d["uvp"][i]
    hem = d["hem_u"][i]
    cx = float(d["centre_u"][i])
    x0, z0, ox, oy = at.o[i]
    c, r = np.meshgrid(np.arange(W) + 0.5, np.arange(HT) + 0.5)
    x, h = x0 + (c - ox) / at.k[i] * (1 if i == 0 else -1), z0 - (r - oy) / at.k[i]
    q = [b[3] - (h - hem) * px_m - 0.5, (b[0] + b[2]) / 2 + (x - cx) * (1 if i == 0 else -1) * px_m - 0.5]
    out = np.stack([map_coordinates(im[..., k], q, order=3, mode="constant", cval=float(plain[k])) for k in range(3)], -1).clip(0, 1)
    # Is all of the lettering on this panel?
    dark = out.mean(2) < 0.5 * plain.mean()
    isl = island_masks(at, d)[i]
    return out, {"photo_px_per_metre": round(float(px_m), 1), "atlas_px_per_photo_px": round(at.k[i] / px_m, 3), "ink_outside_panel_pct": round(100 * float((dark & ~isl).sum() / max(dark.sum(), 1)), 3)}


def ambient(x, f, n=192, reach=0.12):
    import warp as wp
    wp.config.quiet = True
    wp.init()

    @wp.kernel
    def ao(m: wp.uint64, p: wp.array(dtype=wp.vec3), nn: wp.array(dtype=wp.vec3), rays: int, reach: float, out: wp.array(dtype=float)):
        i = wp.tid()
        st = wp.rand_init(7, i)
        s = float(0.0)
        for _ in range(rays):
            d = wp.normalize(nn[i] + wp.sample_unit_sphere_surface(st))
            q = wp.mesh_query_ray(m, p[i] + nn[i] * 0.0006, d, reach)
            if q.result:
                s += 1.0 - q.t / reach
        out[i] = 1.0 - s / float(rays)
    N = normals(x, f)
    V = lambda q: wp.array(q.astype(np.float32), dtype=wp.vec3, device="cuda:0")
    mesh = wp.Mesh(points=V(x), indices=wp.array(f.ravel().astype(np.int32), dtype=int, device="cuda:0"))
    out = wp.zeros(len(x), dtype=float, device="cuda:0")
    wp.launch(ao, len(x), [mesh.id, V(x), V(N), n, reach], [out], device="cuda:0")
    return out.numpy()


def normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def jersey_normal(size=512, wales=32):
    """Plain knit: columns of V-shaped stitches (same formula as the smoke tee). 0.7 mm per column at TILE."""
    y, x = np.mgrid[0:size, 0:size] / size * wales
    fx = x % 1 - 0.5
    h = np.cos(np.pi * (2 * abs(fx) - 0.5)) * (0.55 + 0.45 * (0.5 + 0.5 * np.cos(2 * np.pi * (y - 1.1 * abs(fx)))))
    g = [np.roll(h, -1, k) - np.roll(h, 1, k) for k in (1, 0)]
    s = 0.75 * size / 1024 * 64 / wales
    n = np.dstack([-g[0] * s, g[1] * s, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def splat(at, d, val, size, only=None):
    """Vertex values -> atlas image of the given size, dense mesh."""
    import torch
    from uv_bake import covered, fill_empty
    w, h = size
    img, on = torch.zeros(w * w, device="cuda"), torch.zeros(w * w, dtype=torch.bool, device="cuda")
    vt = torch.from_numpy(val.astype(np.float32)).cuda()
    for i in (0, 1) if only is None else (only,):
        f = d["f"][d["panel"] == i]
        q = torch.from_numpy((at.px(i, np.nan_to_num(d["uvp"][i])) * [w / W, h / HT]).astype(np.float32)).cuda() - 0.5
        ft = torch.from_numpy(f).long().cuda()
        for p, k, b in covered(q[ft], ft, w):
            img[p], on[p] = (vt[ft[k]] * b).sum(1), True
    img, on = img.view(w, w)[:h].cpu().numpy(), on.view(w, w)[:h].cpu().numpy()
    return fill_empty(img[..., None], on).reshape(h, w)


def jpg(a, q):
    b = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(b, "JPEG", quality=q, subsampling=0)
    return b.getvalue()


def write_glb(path, prim, images, name):
    """prim: positions/normals (glTF axes), uv0, uv1, indices. images: base, orm, normal JPEG bytes."""
    blob, views, acc = b"", [], []

    def add(b, target=None):
        nonlocal blob
        blob += b"\0" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), **({"target": target} if target else {})})
        blob += b
        return len(views) - 1

    def accessor(a, kind, comp, target):
        acc.append({"bufferView": add(a.tobytes(), target), "componentType": comp, "count": len(a), "type": kind, **({"min": a.min(0).tolist(), "max": a.max(0).tolist()} if kind == "VEC3" else {})})
        return len(acc) - 1
    at = {k: accessor(prim[k].astype(np.float32), t, 5126, 34962) for k, t in (("POSITION", "VEC3"), ("NORMAL", "VEC3"), ("TEXCOORD_0", "VEC2"), ("TEXCOORD_1", "VEC2"))}
    idx = accessor(prim["indices"].astype(np.uint32).ravel(), "SCALAR", 5125, 34963)
    ims = [{"name": n, "mimeType": "image/png" if b[:4] == b"\x89PNG" else "image/jpeg", "bufferView": add(b)} for n, b in images.items()]
    g = {"asset": {"version": "2.0", "generator": "overfit-tee track_a finish.py"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
         "meshes": [{"name": name, "primitives": [{"attributes": at, "indices": idx, "material": 0}]}], "images": ims, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
         "textures": [{"source": i, "sampler": 0} for i in range(3)], "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular"],
         "materials": [{"name": f"{name}_jersey", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
                        "occlusionTexture": {"index": 1}, "normalTexture": {"index": 2, "texCoord": 1},
                        "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [SHEEN] * 3, "sheenRoughnessFactor": SHEEN_ROUGH}, "KHR_materials_specular": {"specularFactor": SPEC / 0.5}}}],
         "bufferViews": views, "accessors": acc, "buffers": [{"byteLength": len(blob)}]}
    j = json.dumps(g).encode()
    j += b" " * (-len(j) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)


def web_prim(d, at, xw):
    """One outer layer plus a folded-in edge at every opening, so that hem, cuffs and collar show thickness."""
    f, pan, nc = d["coarse_f"], d["coarse_panel"], int(d["n_coarse"])
    N = normals(d["x"], d["f"])[:nc]
    P_, N_, U0, U1, F = [], [], [], [], []
    base = {}
    metric = lambda i, v: d["grd"][i, v] * [1 if i == 0 else -1, -1] / TILE
    c = 0
    for i in (0, 1):
        used = np.unique(f[pan == i])
        mp = np.full(nc, -1)
        mp[used] = c + np.arange(len(used))
        base[i] = mp
        P_.append(xw[used]), N_.append(N[used]), U0.append(at.uv(i, d["uvp"][i, used])), U1.append(metric(i, used)), F.append(mp[f[pan == i]])
        c += len(used)
    h = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    fi = np.tile(np.arange(len(f)), 3)
    key = np.sort(h, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    h, fi = h[b], fi[b]
    # direction into the cloth at every rim vertex
    into = np.zeros((nc, 3))
    cen = xw[f[fi]].mean(1)
    for k in (0, 1):
        np.add.at(into, h[:, k], cen - xw[h].mean(1))
    tang = np.zeros((nc, 3))
    np.add.at(tang, h[:, 0], xw[h[:, 1]] - xw[h[:, 0]]), np.add.at(tang, h[:, 1], xw[h[:, 1]] - xw[h[:, 0]])
    for i in (0, 1):
        s = pan[fi] == i
        e = h[s]
        u = np.unique(e)
        t = tang[u] / np.maximum(np.linalg.norm(tang[u], axis=1, keepdims=True), 1e-12)
        w = into[u] - (into[u] * t).sum(1, keepdims=True) * t - (into[u] * N[u]).sum(1, keepdims=True) * N[u]
        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
        q1, q2 = xw[u] - RIM * N[u], xw[u] - 1.15 * RIM * N[u] + FOLD * w
        uv, m0 = at.uv(i, d["uvp"][i, u]), metric(i, u)
        a = np.full(nc, -1)
        a[u] = np.arange(len(u))
        n = len(u)
        P_ += [xw[u], q1, q1, q2]
        N_ += [-w, -w, -N[u], -N[u]]
        U0 += [uv] * 4
        U1 += [m0, m0 + [0, RIM / TILE], m0, m0 + [0, FOLD / TILE]]
        e0, e1 = a[e[:, 0]] + c, a[e[:, 1]] + c
        F += [np.c_[e1, e0, e0 + n], np.c_[e1, e0 + n, e1 + n], np.c_[e1 + 2 * n, e0 + 2 * n, e0 + 3 * n], np.c_[e1 + 2 * n, e0 + 3 * n, e1 + 3 * n]]
        c += 4 * n
    yup = lambda q: np.stack([q[:, 0], q[:, 2], -q[:, 1]], 1)
    return {"POSITION": yup(np.concatenate(P_)), "NORMAL": yup(np.concatenate(N_)), "TEXCOORD_0": np.concatenate(U0), "TEXCOORD_1": np.concatenate(U1), "indices": np.concatenate(F)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["mode1", "mode2"], required=True)
    ap.add_argument("--shell", required=True)
    ap.add_argument("--meta", help="Mode 2 only: it also holds measurements of the back photo")
    ap.add_argument("--out", required=True)
    for k in ("front", "front-mask", "back", "back-mask"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    if a.mode == "mode1" and (a.back or a.back_mask or a.front or a.meta):
        raise SystemExit("Mode 1 uses the TRELLIS.2 colours only")
    os.makedirs(a.out, exist_ok=True)
    d, meta = dict(np.load(f"{a.shell}/shell.npz")), json.load(open(a.meta)) if a.meta else None
    d["uvp"] = d["grd"] = d["U"]
    at, rep = Atlas(d["uvp"]), {"mode": a.mode}
    isl = island_masks(at, d)
    rep["texels_per_garment_height"] = {"front": round(at.k[0] * at.H), "back": round(at.k[1] * at.H)}
    rep["texels_per_mm"] = [round(k / 1000, 2) for k in at.k]
    if a.mode == "mode1":
        im = native(at, a.shell, d)
        L = [lab(im[i])[isl[i]] for i in (0, 1)]
        rep["native_lab_median"] = {k: np.median(L[i], 0).round(2).tolist() for i, k in enumerate(("front", "back"))}
        allL = np.concatenate(L)
        cloth = np.median(allL[allL[:, 0] > np.median(allL[:, 0]) - 15], 0)
        goal = lab(np.full((1, 1, 3), FABRIC, np.float32))[0, 0] + [0, 0, 1.1]
        gain = goal[0] / cloth[0]
        rep["calibration"] = {"L_gain": round(float(gain), 4), "a_shift": round(float(goal[1] - cloth[1]), 3), "b_shift": round(float(goal[2] - cloth[2]), 3), "note": "one value for front and back"}
        for i in (0, 1):
            q = lab(im[i]) * np.float32([gain, 1, 1]) + np.float32([0, goal[1] - cloth[1], goal[2] - cloth[2]])
            im[i] = rgb(q)
    else:
        im = []
        for i, (p, m, k) in enumerate(((a.front, a.front_mask, "front"), (a.back, a.back_mask, "back"))):
            x, rep[f"placement_{k}"] = photo(at, i, p, m, meta[k], d)
            im.append(x)
        # Seams: the last 20 mm fade into the common cloth colour of both photos.
        med = [np.median(im[i][isl[i]], 0) for i in (0, 1)]
        rep["photo_median_srgb"] = [q.round(4).tolist() for q in med]
        both = (med[0] + med[1]) / 2
        for i in (0, 1):
            f = d["coarse_f"][d["coarse_panel"] == i]
            e, c = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
            both_p = ~np.isnan(d["U"][:, :, 0]).any(0)  # vertices in both panels = seams
            e = e[(c == 1) & both_p[e].all(1)]
            line = np.ones((HT, W), np.uint8)
            for s in at.px(i, d["uvp"][i][e]):
                cv2.line(line, tuple(int(q) for q in s[0]), tuple(int(q) for q in s[1]), 0, 2)
            r = cv2.distanceTransform(line, cv2.DIST_L2, 5) / (at.k[i] * 0.020)
            w = np.clip(r, 0, 1)
            w = np.where(im[i].mean(2) < 0.7 * both.mean(), 1, w * w * (3 - 2 * w))[..., None]  # ink is never faded
            im[i] = im[i] * w + both * (1 - w)
    base = np.where((np.arange(W) < (at.o[1][2] - 30))[None, :, None], im[0], im[1])
    base = np.minimum(base, CLIP)
    both_m = isl[0] | isl[1]
    near = distance_transform_edt(~both_m, return_distances=False, return_indices=True)
    base = base[near[0], near[1]]
    ao = ambient(d["x"], d["f"])
    hw = (W // 2, HT // 2)
    aoi = gaussian_filter(splat(at, d, ao, hw), 1.5)
    rng = np.random.default_rng(5)
    r = gaussian_filter(rng.normal(0, 1, aoi.shape), 1.5)
    orm = np.dstack([aoi, np.clip(ROUGH + 0.012 * r / r.std(), 0.79, 0.89), np.zeros_like(aoi)])
    rep["ao_p5_p50_p95"] = np.quantile(ao, [0.05, 0.5, 0.95]).round(3).tolist()
    Image.fromarray((base * 255).round().astype(np.uint8)).save(f"{a.out}/base_color.png")
    Image.fromarray((orm * 255).round().astype(np.uint8)).save(f"{a.out}/orm.png")
    Image.fromarray((jersey_normal() * 255).round().astype(np.uint8)).save(f"{a.out}/normal.png")
    nc = int(d["n_coarse"])
    prim = web_prim(d, at, d["x"][:nc])
    write_glb(f"{a.out}/plain.glb", prim, {"tee_base_color": open(f"{a.out}/base_color.png", "rb").read(), "tee_orm": jpg(orm, 90), "tee_jersey_normal": jpg(jersey_normal(), 95)}, f"track_a_{a.mode}")
    # corners for the .blend
    F, pan = d["f"], d["panel"]
    uv0, uv1 = np.empty((len(F), 3, 2)), np.empty((len(F), 3, 2))
    for i in (0, 1):
        s = pan == i
        uv0[s] = at.uv(i, d["uvp"][i][F[s]])
        uv1[s] = d["grd"][i][F[s]] * [1 if i == 0 else -1, -1] / TILE
    np.savez(f"{a.out}/dense.npz", v=d["x"], f=F, uv0=uv0, uv1=uv1, params=[SHEEN, SHEEN_ROUGH, SPEC])
    rep.update(web_triangles=len(prim["indices"]), dense_triangles=len(F), back_photo_files_opened=sorted(set(OPENED)), seconds=round(time.time() - T0, 2))
    with open(f"{a.out}/finish_report.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    if os.environ.get("TEE_STATS_JSON"):
        with open(os.environ["TEE_STATS_JSON"], "w") as fh:
            json.dump({"cold_start_sec": rep["seconds"], **rep}, fh)
    print(json.dumps(rep))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
