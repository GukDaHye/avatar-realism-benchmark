"""Known answers for bake_track_d.py. Run on the H200: LD_LIBRARY_PATH=$P/lib $P/bin/python tests/test_track_d_bake.py (P = envs/track_d)."""
import json
import os
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts/garment/remote/track_d"))
import bake_track_d as b  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402


def face_colours(path):
    """Mean position (Z up) and texture colour of every face, read back from the GLB."""
    g = trimesh.load(path, force="mesh")
    p, uv = g.vertices[g.faces].mean(1), g.visual.uv[g.faces].mean(1)
    im = np.asarray(g.visual.material.baseColorTexture.convert("RGB")).astype(float) / 255
    at = lambda x: np.clip((x * im.shape[0]).astype(int), 0, im.shape[0] - 1)
    return np.c_[p[:, 0], -p[:, 2], p[:, 1]], im[at(1 - uv[:, 1]), at(uv[:, 0])]


with tempfile.TemporaryDirectory() as d:
    m = trimesh.creation.icosphere(subdivisions=5)
    v = m.vertices * [0.3, 0.15, 0.5]
    grad = lambda p: np.c_[p[:, 0] / 0.6 + 0.5, p[:, 1] / 0.3 + 0.5, p[:, 2] + 0.5]
    np.savez(f"{d}/s.npz", v=v, f=m.faces, label=np.zeros(len(v), int), za=1.0)
    np.savez(f"{d}/t.npz", cv=v, c=np.clip(grad(v), 0, 1))
    b.open_flat, keep_open = (lambda v, *r: (v, {})), b.open_flat  # geometry has its own test below
    b.atlas(types.SimpleNamespace(skin=f"{d}/t.npz", split=f"{d}/s.npz", garment="t", out=d))
    p, got = face_colours(f"{d}/t_mode1.glb")
    err = np.abs(got - grad(p))
    print("atlas colour error max", err.max().round(4), "mean", err.mean().round(4))
    assert err.max() < 0.04

    # Back photo: left half red, right half green. Seen from behind, image left = +X. A grey front must stay grey.
    np.savez(f"{d}/t.npz", cv=v, c=np.full_like(v, 0.5))
    b.atlas(types.SimpleNamespace(skin=f"{d}/t.npz", split=f"{d}/s.npz", garment="t", out=d))
    os.makedirs(f"{d}/cutouts")
    yy, xx = np.mgrid[0:1000, 0:800]
    mask = (((xx - 400) / 300) ** 2 + ((yy - 500) / 450) ** 2 < 1)
    im = np.zeros((1000, 800, 4), np.uint8)
    im[mask] = [0, 200, 0, 255]
    im[mask & (xx < 400)] = [0, 0, 200, 255]  # BGR red
    cv2.imwrite(f"{d}/cutouts/t_back_delit_rgba.png", im), cv2.imwrite(f"{d}/cutouts/t_back_mask.png", mask.astype(np.uint8) * 255)
    json.dump({"axes": {"rotation": np.eye(3).tolist()}}, open(f"{d}/fit.json", "w"))
    b.back(types.SimpleNamespace(atlas=f"{d}/t_atlas.npz", axes=f"{d}/fit.json", inputs=d, garment="t", out=d))
    p, got = face_colours(f"{d}/t_mode2.glb")
    back, front = p[:, 1] > 0.12, p[:, 1] < -0.05
    left, right = got[back & (p[:, 0] > 0.03)], got[back & (p[:, 0] < -0.03)]
    assert (left[:, 0] > left[:, 1] + 0.3).all() and (right[:, 1] > right[:, 0] + 0.3).all(), "back photo mirrored"
    assert np.abs(got[front] - 0.5).max() < 0.02, "front changed"

# Outer skin: of a hollow shell (outer and inner wall) only the outer wall stays.
o, i = trimesh.creation.icosphere(subdivisions=4), trimesh.creation.icosphere(subdivisions=4)
i.apply_scale(0.9), i.invert()
o = trimesh.util.concatenate([o, i])
o.vertices *= [0.3, 0.05, 0.5]
keep, _ = b.outer_skin(o.vertices, o.faces, "", "")
mid = o.triangles_center[:, 2] > -0.3  # the underside of the sphere counts as a hem cap
outer = np.arange(len(keep)) < len(keep) // 2
assert keep[outer & mid].all() and not keep[~outer & mid].any(), "wrong wall kept"

# Opening a flat box: deeper, same outline.
m = trimesh.creation.box((0.6, 0.06, 1.0)).subdivide_to_size(0.03)
w, rep = keep_open(np.asarray(m.vertices), np.asarray(m.faces), np.zeros(len(m.vertices), int), 1.0, True)
print(rep)
assert np.ptp(w[:, 1]) > 0.3 and np.allclose(w[:, [0, 2]], m.vertices[:, [0, 2]])
# Long edges: none left, same area, still closed.
m = trimesh.creation.box((0.3, 0.1, 1.0))
w, same, f = b.split_long(np.asarray(m.vertices), [np.asarray(m.vertices)], np.asarray(m.faces, dtype=np.int64), 0.05)
q = trimesh.Trimesh(w, f, process=False)
assert q.is_watertight and np.isclose(q.area, m.area) and q.edges_unique_length.max() <= 0.05 and np.allclose(w, same)
print("ok")
