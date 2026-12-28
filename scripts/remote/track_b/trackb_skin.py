"""Body skin maps that continue the Gate 1 neck: colour, relief, roughness, SSS and specular in the MHR UV layout."""
import os
import sys

import cv2
import numpy as np

import trackb_geometry as g

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
import common as c  # noqa: E402
from author_skin_layers import normal_from_height, save_normal  # noqa: E402

# Target body values (skin_spec.json facial_skin ranges; Track B task sheet).
TARGET = {"roughness_map": 0.54, "sss_weight_map": 0.32, "specular_map": 0.45}
FADE = (0.01, 0.16)  # metres below the seam over which the neck values turn into the body values

# Fine tone variation (noise scale in mm, standard deviation of log albedo). Calibrated so that every band from
# 0.35 to 5.6 mm has the contrast measured on the Gate 1 neck; without it the skin texture ends at the seam.
GRAIN = ((0.35, 0.024), (0.55, 0.010), (1.2, 0.0095), (2.6, 0.007))
RELIEF = ((0.35, 0.007), (0.8, 0.007), (2.2, 0.008))  # mm of height, the Gate 1 values for skin outside the photo


def texel_size_mm(xyz, px):
    """Per triangle: millimetres per texel along u and v. xyz (T,3,3) in metres, px (T,3,2) in texels."""
    e = np.stack([px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]], -1)
    d = np.stack([xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]], -1)
    det = np.linalg.det(e)
    ok = np.abs(det) > 1e-6
    out = np.full((len(px), 2), np.nan)
    out[ok] = np.linalg.norm(d[ok] @ np.linalg.inv(e[ok]), axis=1) * 1000
    return np.where(np.isfinite(out), out, np.nanmedian(out, axis=0))


def read_map(path, linear_rgb=False):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    x = im.astype(np.float32) / (65535 if im.dtype == np.uint16 else 255)
    if linear_rgb:
        return c.srgb_to_lin(x[..., 2::-1])
    return x if x.ndim == 2 else x[..., 0]


def sample(img, uv):
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0] * w - 0.5, 0, w - 1).astype(np.float32)
    y = np.clip((1 - uv[:, 1]) * h - 0.5, 0, h - 1).astype(np.float32)
    # cv2.remap accepts at most 32767 rows; one row of points is folded into a block.
    n = int(np.ceil(np.sqrt(len(x))))
    pad = n * n - len(x)
    f = lambda q: np.pad(q, (0, pad), mode="edge").reshape(n, n)
    return cv2.remap(img, f(x), f(y), cv2.INTER_LINEAR).reshape(n * n, -1)[:len(x)]


def seam_profile(theta, values, bins=72, sigma_deg=12.0):
    """Smooth periodic function of the angle around the neck; returns fn(theta) -> (N, C)."""
    grid = (np.arange(bins) + 0.5) / bins * 2 * np.pi - np.pi
    d = (grid[:, None] - theta[None] + np.pi) % (2 * np.pi) - np.pi
    w = np.exp(-0.5 * (d / np.radians(sigma_deg)) ** 2) + 1e-9
    tab = w @ values / w.sum(1, keepdims=True)
    gx = np.concatenate([grid - 2 * np.pi, grid, grid + 2 * np.pi])
    tab = np.tile(tab, (3, 1))
    return lambda t: np.stack([np.interp(t, gx, tab[:, k]) for k in range(tab.shape[1])], -1)


def paint_body(verts, tris, tri_uv, joints, frame, neck_theta, neck_values, out_dir, res=4096):
    """neck_values: {"albedo": linear RGB, "roughness_map": .., ...} sampled on the head just above the seam."""
    px = tri_uv * [res, -res] + [0, res]
    idx, bary, _ = c.raster(px, res, res)
    on = idx >= 0
    pos = np.einsum("nk,nkc->nc", bary[on], verts[tris[idx[on]]]).astype(np.float32)
    theta, radius, height = frame.split(pos)
    below = np.maximum(np.maximum(-height, 0), 0.6 * np.maximum(radius - 0.075, 0))
    fade = g._smooth01((below - FADE[0]) / (FADE[1] - FADE[0]))[:, None]

    lab = c.lin_to_lab(neck_values["albedo"][None].astype(np.float32))[0]
    seam, body = seam_profile(neck_theta, lab)(theta), np.median(lab, 0)
    col = seam * (1 - fade) + body * fade
    mm = pos * 1000
    # Broad, faint tone variation as on real skin, zero at the seam.
    mott = 0.6 * c.noise3(mm, 45.0, 1) + 0.4 * c.noise3(mm, 14.0, 2)
    red = c.noise3(mm, 30.0, 3)
    warm = np.zeros(len(pos), np.float32)
    for names, size, amp in ((("l_elbow", "r_elbow"), 0.045, 1.0), (("l_knee", "r_knee"), 0.06, 1.0)):
        for n in names:
            warm = np.maximum(warm, amp * np.exp(-((pos - joints[g.J[n]]) ** 2).sum(1) / (2 * size**2)))
    for s in "lr":  # hands and feet are slightly warmer than the trunk
        fore = g._unit(joints[g.J[f"{s}_wrist"]] - joints[g.J[f"{s}_elbow"]])
        d = (pos - joints[g.J[f"{s}_wrist"]]) @ fore
        near = np.linalg.norm(pos - joints[g.J[f"{s}_wrist"]], axis=1) < 0.25
        warm = np.maximum(warm, 0.8 * g._smooth01(d / 0.09) * near)
        d = joints[g.J[f"{s}_ankle"]][2] - pos[:, 2]
        warm = np.maximum(warm, 0.8 * g._smooth01(d / 0.07))
    f = fade[:, 0]
    col[:, 0] += f * (0.7 * mott - 1.2 * warm)
    col[:, 1] += f * (0.4 * red + 2.0 * warm)
    col[:, 2] += f * (0.3 * mott + 0.5 * warm)

    os.makedirs(out_dir, exist_ok=True)
    img = np.zeros((res, res, 3), np.float32)
    tone = sum(k * c.noise3(mm, size, 60 + i) for i, (size, k) in enumerate(GRAIN))
    img[on] = c.lab_to_lin(col[None])[0] * np.exp(tone)[:, None]
    c.save_rgb(f"{out_dir}/body_albedo.png", c.pad(img, on))
    h = np.zeros((res, res), np.float32)
    h[on] = sum(k * c.noise3(mm, size, 70 + i) for i, (size, k) in enumerate(RELIEF))
    size = np.zeros((res, res, 2), np.float32)
    size[on] = np.clip(texel_size_mm(verts[tris], px), 0.02, 2.0)[idx[on]]
    save_normal(f"{out_dir}/body_macro_normal.png", normal_from_height(c.pad(h, on), c.pad(size, on)))
    grain = np.clip(0.6 * c.noise3(mm, 1.1, 51) + 0.4 * c.noise3(mm, 4.5, 52), -2.2, 2.2)  # as on the head
    fine = {"roughness_map": 0.008, "sss_weight_map": 0.004, "specular_map": 0.004}
    report = {}
    for name, target in TARGET.items():
        val = seam_profile(neck_theta, neck_values[name])(theta)[:, 0] * (1 - f) + target * f
        val = val + fine[name] * grain
        m = np.zeros((res, res), np.float32)
        m[on] = val
        c.save_gray(f"{out_dir}/body_{name}.png", c.pad(m, on), bits=16)
        report[name] = {"p1": round(float(np.percentile(val, 1)), 4), "p99": round(float(np.percentile(val, 99)), 4)}
    return {"resolution": res, "texels_covered_pct": round(float(on.mean() * 100), 2),
            "body_lab_median": body.round(2).tolist(), "maps": report}
