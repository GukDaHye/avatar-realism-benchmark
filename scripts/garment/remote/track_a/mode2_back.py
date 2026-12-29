#!/usr/bin/env python3
"""Mode 2 (front + back): puts the de-lit back photo on the back of a Mode 1 TRELLIS.2 mesh. TRELLIS.2-4B takes one image, so this is a post-step.

  gpu_lock_h200.sh envs/track_a/bin/python mode2_back.py --raw raw_1536/blazer/raw.glb --fit-report mode1_1536/blazer/blazer_fit_report.json \\
      --garment blazer --shared <gate1_garment> --out mode2/blazer/raw_mode2.glb --report mode2/blazer/mode2.json

In the photo pose (before fitting): 1. the back silhouette of the mesh is warped onto the back mask, 2. photo colour goes into the atlas where
the back camera sees the cloth, faded out towards the side seams, 3. photo relief (seams, zip, yoke, pleat, weave) becomes a tangent normal map.
fit_garment.py then runs unchanged. Back faces get their own material, because only they carry the photo normal map."""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase1")]
import hygiene  # noqa: E402
import run_trellis2  # noqa: E402,F401  (stubs for the non-commercial modules)
import uv_bake as ub  # noqa: E402

DEV = "cuda"
RELIEF = {"blazer": 0.10, "skirt": 0.09, "shirt": 0.11}  # RMS slope of the photo relief
step = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(((x - a) / (b - a)).clip(0, 1))
ten = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=DEV, dtype=torch.float32)


def lab(rgb):
    return cv2.cvtColor(np.float32(rgb)[None] / 255, cv2.COLOR_RGB2LAB)[0]


def contour(mask):
    c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    t = np.roll(c, -6, 0) - np.roll(c, 6, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return c, np.c_[t[:, 1], -t[:, 0]]


def fill(p, f, size):
    im = np.zeros((size, size), np.uint8)
    for t in np.round(p[f]).astype(np.int32):
        cv2.fillConvexPoly(im, t, 1)
    return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


iou = lambda a, b: float(((a > 0) & (b > 0)).sum() / ((a > 0) | (b > 0)).sum())


def warp_to_mask(p, f, mask, H):
    """Smooth 2D displacement (pixels) that brings the mesh silhouette onto the photo silhouette. H: garment height in pixels."""
    q, size = p.copy(), mask.shape[0]
    cm, nm = contour(mask)
    tree = cKDTree(cm)
    for it, s in enumerate(np.linspace(0.10, 0.025, 10) * H):
        c, n = contour(fill(q, f, size))
        c, n = c[::3], n[::3]
        d, i = tree.query(c)
        ok = (d < 0.08 * H) & ((nm[i] * n).sum(1) > 0.6)
        if ok.sum() < 50:
            break
        src, mv = c[ok], (cm[i] - c)[ok]
        out = np.empty_like(q)
        for k in range(0, len(q), 20000):
            r2 = ((q[k:k + 20000, None] - src[None]) ** 2).sum(2)
            w = np.exp(-r2 / (2 * s * s)) + 1e-4 * np.exp(-r2 / (2 * (0.25 * H) ** 2)) + 1e-12
            out[k:k + 20000] = (w @ mv) / w.sum(1, keepdims=True)
        q += out
    return q - p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("raw", "fit-report", "garment", "shared", "out", "report"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    rep = {"base_mesh": a.raw, "native_multiview_supported": False}
    R = np.array(json.load(open(a.fit_report))["axes"]["rotation"], float)  # importer axes -> front = -Y
    meta = json.load(open(f"{a.shared}/garment_meta.json"))["garments"][a.garment]["views"]
    x0, y0, x1, y1 = meta["back"]["mask_bbox_px"]
    with hygiene.staged_job("track_a_mode2") as job:
        for k in ("delit_rgba", "mask"):
            shutil.copy(f"{a.shared}/cutouts/{a.garment}_back_{k}.png", f"{job}/{k}.png")
        photo = np.array(Image.open(f"{job}/delit_rgba.png").convert("RGBA"))
        mask = np.array(Image.open(f"{job}/mask.png").convert("L")) > 127
    side = int(max(mask.shape) * 1.0) + 80  # square canvas with a margin
    oy, ox = (side - mask.shape[0]) // 2, (side - mask.shape[1]) // 2
    M, P = np.zeros((side, side), np.uint8), np.zeros((side, side, 4), np.uint8)
    M[oy:oy + mask.shape[0], ox:ox + mask.shape[1]], P[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask, photo
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    g = trimesh.load(a.raw, force="mesh", process=False)
    v, f, uv = np.array(g.vertices), np.array(g.faces), np.array(g.visual.uv)
    base = np.array(g.visual.material.baseColorTexture.convert("RGB"))
    mr = g.visual.material.metallicRoughnessTexture.convert("RGB")
    S = base.shape[0]
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # glTF -> Blender
    w = np.load(os.path.join(os.path.dirname(a.raw), "photo_pose.npy")).astype(float) @ (R @ B).T
    lo, hi = w.min(0), w.max(0)
    H = y1 - y0
    k = H / (hi[2] - lo[2])
    kx = (x1 - x0) / (hi[0] - lo[0])
    rep["photo_px_per_unit"] = {"vertical": round(k, 1), "horizontal": round(kx, 1), "width_ratio_mesh_to_photo": round(k / kx, 4)}
    pix = lambda q: np.c_[(x0 + x1) / 2 + ox - (q[:, 0] - (lo[0] + hi[0]) / 2) * kx, y0 + oy + (hi[2] - q[:, 2]) * k]  # seen from behind: +X is left
    p = pix(w)

    # 1. Silhouette.
    before = iou(fill(p, f, side), M)
    D = warp_to_mask(p, f, M, H)
    rep["back_silhouette_iou"] = {"mode1_mesh_aligned": round(before, 4), "after_warp": round(iou(fill(p + D, f, side), M), 4)}
    zc = np.clip((p[:, 1] - y0 - oy) / H, 0, 1)
    bins = np.clip((zc * 60).astype(int), 0, 59)
    m60 = np.array([np.median(w[bins == b, 1]) if (bins == b).any() else np.nan for b in range(60)])
    m60 = np.interp(np.arange(60), np.flatnonzero(~np.isnan(m60)), m60[~np.isnan(m60)])
    mid = np.interp(zc * 60, np.arange(60) + 0.5, m60)
    half = 0.03 * (hi[2] - lo[2])
    wb = step(w[:, 1] - mid, -half, half)[:, None]  # 1 on the back, 0 on the front
    G = np.clip(D, -0.03 * H, 0.03 * H) * wb
    w2 = w.copy()
    w2[:, 0] -= G[:, 0] / kx
    w2[:, 2] -= G[:, 1] / k
    rep["back_geometry_shift_fraction_of_height"] = {"p50": round(float(np.median(np.linalg.norm(G[wb[:, 0] > 0.5], axis=1)) / H), 4), "max": round(float(np.linalg.norm(G, axis=1).max() / H), 4)}

    # 2. Which texels does the back camera see?
    F = torch.as_tensor(f, device=DEV).long()
    q = p + D
    W, Q, N = ten(w), ten(q), ub.vertex_normals(ten(w), F)
    canvas = 1024
    depth = ub.depth_map(Q * canvas / side, W[:, 1], F, canvas)
    U = ten(np.c_[uv[:, 0], 1 - uv[:, 1]])  # rows as in the image
    fid, bary = ub.rasterize_uv(U, F, S)
    on = fid >= 0
    fi, b = fid[on].long(), bary[on].unsqueeze(-1)
    at = lambda x: (x[F[fi]] * b).sum(1)
    tq, ty, tn = at(Q), at(W)[:, 1], torch.nn.functional.normalize(at(N), dim=1)
    grid = (tq / side * 2 - 1)[None, None]
    pick = lambda im, mode="bilinear": torch.nn.functional.grid_sample(im[None], grid, mode=mode, align_corners=False)[0, :, 0].T
    dmax = torch.nn.functional.max_pool2d(depth[None, None], 5, 1, 2)[0]
    eps = 0.012 * (hi[2] - lo[2])
    vis = (ty > pick(dmax, "nearest")[:, 0] - eps) & (tn[:, 1] > 0.05)
    dist = cv2.distanceTransform(M, cv2.DIST_L2, 5)
    # The feather sits next to the silhouette, where the photo is foreshortened; that is also where the side seams are.
    fade = step(pick(ten(dist)[None])[:, 0], 0.006 * H, 0.035 * H)
    wt = torch.zeros((S, S), device=DEV)
    wt[on] = vis.float() * fade * step(tn[:, 1], 0.05, 0.35)
    # Single texels that flicker between seen and unseen are removed.
    near = on.float()[None, None]
    blur = lambda x: torch.nn.functional.avg_pool2d(x, 9, 1, 4)
    wt = (blur(wt[None, None]) / blur(near).clamp(min=1e-3))[0, 0] * on
    rep["atlas_share_from_back_photo"] = round(float((wt > 0.5).sum() / on.sum()), 3)

    # Colour: the photo keeps its detail, its mean and spread follow the front of the Mode 1 texture, so both halves are one cloth.
    rgb = P[..., :3].astype(np.float32)
    inside = cv2.erode(M, np.ones((9, 9), np.uint8)) > 0
    front = (tn[:, 1] < -0.5).cpu().numpy()
    on_np = on.cpu().numpy()
    lf = lab(base[on_np][front][::17])
    L = cv2.cvtColor(rgb / 255, cv2.COLOR_RGB2LAB)
    lp = L[inside]
    shift = np.median(lf, 0) - np.median(lp, 0)
    rep["photo_to_mode1_front_lab_shift"] = shift.round(2).tolist()
    L += shift
    col = np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1) * 255
    photo_t = pick(ten(col).permute(2, 0, 1))
    alpha = wt[on][:, None]
    out = ten(base)
    out[on] = out[on] * (1 - alpha) + photo_t * alpha

    # 3. Relief: band-passed lightness of the photo, dark = recessed.
    gray = cv2.cvtColor(rgb / 255, cv2.COLOR_RGB2LAB)[..., 0]
    wgt = inside.astype(np.float32)
    ng = lambda s: cv2.GaussianBlur(gray * wgt, (0, 0), s) / np.maximum(cv2.GaussianBlur(wgt, (0, 0), s), 1e-3)
    h = (ng(1.0) - ng(9.0)) * wgt
    gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=1 / 8)
    s = RELIEF[a.garment] / np.sqrt((gx[inside] ** 2 + gy[inside] ** 2).mean() / 2)
    gx, gy = np.clip(gx * s, -0.7, 0.7), np.clip(gy * s, -0.7, 0.7)
    gr = pick(ten(np.dstack([gx, gy])).permute(2, 0, 1))
    ex, ez = ten([[-1.0, 0, 0]]), ten([[0, 0, -1.0]])  # photo right and photo down in 3D
    no = torch.nn.functional.normalize(tn - alpha * (gr[:, :1] * ex + gr[:, 1:] * ez), dim=1)
    # Tangent frame of the atlas (u right, v up), as MikkTSpace sees it.
    c, d = W[F], ten(uv)[F]
    e1, e2, d1, d2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]
    det = (d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])[:, None]
    det = torch.where(det.abs() < 1e-14, torch.full_like(det, 1e-14), det)
    Tf, Bf = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
    T = Tf[fi] - (Tf[fi] * tn).sum(1, keepdim=True) * tn
    T = torch.nn.functional.normalize(T, dim=1)
    Bt = torch.linalg.cross(tn, T)
    Bt = Bt * torch.sign((Bt * Bf[fi]).sum(1, keepdim=True))
    nt = torch.stack([(no * T).sum(1), (no * Bt).sum(1), (no * tn).sum(1).clamp(min=0.2)], 1)
    nt = torch.nn.functional.normalize(nt, dim=1)
    nm = torch.zeros((S, S, 3), device=DEV)
    nm[on] = nt * 0.5 + 0.5
    base2 = ub.fill_empty(out.round().clamp(0, 255).byte().cpu().numpy(), on_np)
    nm2 = ub.fill_empty((nm * 255).round().byte().cpu().numpy(), on_np)
    rough = np.array(mr)

    # Back faces carry the photo relief.
    fw = torch.zeros(len(f), device=DEV).index_add_(0, fi, wt[on]) / torch.bincount(fi, minlength=len(f)).clamp(min=1)
    back = (fw > 0.02).cpu().numpy()
    v2 = v + (w2 - w) @ (R @ B)
    sc = trimesh.Scene()
    im = {"b": Image.fromarray(base2), "r": Image.fromarray(rough), "n": Image.fromarray(nm2)}
    for name, sel in (("front", ~back), ("back", back)):
        mat = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=im["b"], metallicRoughnessTexture=im["r"], metallicFactor=1.0, roughnessFactor=1.0,
                                                  doubleSided=True, **({"normalTexture": im["n"]} if name == "back" else {}))
        used, inv = np.unique(f[sel], return_inverse=True)
        sc.add_geometry(trimesh.Trimesh(v2[used], inv.reshape(-1, 3), process=False, visual=trimesh.visual.TextureVisuals(uv=uv[used], material=mat)), node_name=name, geom_name=name)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sc.export(a.out)
    torch.cuda.synchronize()
    rep.update(back_faces_share=round(float(back.mean()), 3), temp_input_residuals=hygiene.residuals(job), torch_peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               projection_sec=round(time.time() - T0, 2))
    with open(a.report, "w") as fo:
        json.dump(rep, fo, indent=1)
    if os.environ.get("GARMENT_STATS_JSON"):
        with open(os.environ["GARMENT_STATS_JSON"], "w") as fo:
            json.dump({"warm_infer_sec": rep["projection_sec"]}, fo)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
