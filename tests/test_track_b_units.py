"""Unit tests for Track B. Synthetic shapes and the public MHR rig live only here and in tmp_path, never in outputs/.

Runs in .venv-sam3d on the GPU server (CPU only). Tests that need the public MHR rig or the cached GNM topology
are skipped where those files are missing.
"""
import glob
import json
import os
import sys
import types
import urllib.request

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "remote", "track_b"))
import check_hf_access as hf  # noqa: E402
import measure_body_distortion as dist  # noqa: E402
import normalize_apose_and_stitch as norm  # noqa: E402
import trackb_geometry as g  # noqa: E402

RIG = os.path.join(ROOT, "tmp", "mhr_public", "assets", "mhr_model.pt")
GNM = sorted(glob.glob(os.path.join(os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache"),
                                    "hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_head.npz")))


def tube(radius, zs, seg, cap=False):
    """Quad tube around Z with radius(z), outward facing. cap closes both ends."""
    th = np.arange(seg) / seg * 2 * np.pi
    v = np.array([[radius(z) * np.cos(t), radius(z) * np.sin(t), z] for z in zs for t in th])
    q = [[i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j]
         for i in range(len(zs) - 1) for j in range(seg)]
    if cap:
        n = len(v)
        v = np.vstack([v, [0, 0, zs[0]], [0, 0, zs[-1]]])
        last = (len(zs) - 1) * seg
        q += [[(j + 1) % seg, j, n] for j in range(seg)] + [[last + j, last + (j + 1) % seg, n + 1] for j in range(seg)]
    return v, q


def uv_of(v, polys):
    return [np.stack([v[p][:, 0] * 0.5 + 0.5, v[p][:, 2] * 0.2 + 0.3], 1) for p in polys]


@pytest.fixture(scope="session")
def rig():
    if not os.path.isfile(RIG):
        pytest.skip("public MHR rig not downloaded")
    pytest.importorskip("torch")
    return norm.load_mhr(RIG)


@pytest.fixture(scope="session")
def body(rig):
    run, r = rig
    pred = np.zeros(g.N_PARAMS)
    pred[3:130] = np.random.default_rng(1).normal(0, 0.12, 127)
    pred[130:136] = [0.1, -0.05, 0.08, 0.05, -0.04, 0.1]
    params, v, j = norm.pose_body(run, np.zeros(45), pred)
    return {"verts": v, "joints": j, "params": params, "pred": pred, **r}


# ------------------------------------------------------------ Hugging Face gate

def fake_get(codes):
    def get(url, token, byte_range=None):
        repo = next((r for r in hf.REPOS if r in url), None)
        return (codes[repo], b"", {}) if repo else (200, b'{"name": "someone"}', {})
    return get


@pytest.mark.parametrize("dino,vith,selected", [(403, 403, None), (206, 206, hf.REPOS[0]), (403, 206, hf.REPOS[1])])
def test_repo_selection(dino, vith, selected):
    out = hf.check(get=fake_get(dict(zip(hf.REPOS, (dino, vith)))))
    assert out["selected_repo"] == selected
    assert out["repos"][hf.REPOS[0]]["http_status"] == (200 if dino == 206 else dino)


def test_one_gated_file_blocks_the_repo():
    files = {"a": {"http_status": 206}, "b": {"http_status": 403}}
    assert hf.classify(files) == 403


def test_token_is_not_sent_to_the_file_host():
    req = urllib.request.Request("https://huggingface.co/x", headers={"Authorization": "Bearer secret"})
    new = hf.NoAuthRedirect().redirect_request(req, None, 302, "Found", {}, "https://cdn.example/x")
    assert "Authorization" not in new.headers


# ------------------------------------------------------------ measurements

def test_circle_perimeter_and_centroid():
    v, q = tube(lambda z: 0.1, np.linspace(0, 1, 11), 256)
    loops = g.section(v + [0.2, 0.1, 0], g.triangulate(q), np.array([0, 0, 0.53]), np.array([0, 0, 1.0]))
    assert len(loops) == 1
    per, c = g.hull_perimeter(loops[0], np.array([0, 0, 1.0]))
    assert per == pytest.approx(2 * np.pi * 0.1, rel=1e-3)
    assert np.allclose(c, [0.2, 0.1, 0.53], atol=1e-6)


def test_volume_and_volume_below_plane():
    v, q = tube(lambda z: 0.1, np.linspace(0, 1, 11), 256, cap=True)
    t = g.triangulate(q)
    assert g.signed_volume(v, t) == pytest.approx(np.pi * 0.01, rel=1e-3)
    n = g.collar_normal(25)  # a tilted cut through the axis at 0.4 leaves exactly 40 %
    assert g.volume_below(v, t, np.array([0, 0, 0.4]), n) == pytest.approx(0.4 * np.pi * 0.01, rel=1e-3)


def test_surface_distance_of_a_known_offset():
    zs = np.linspace(0, 1, 60)
    a, q = tube(lambda z: 0.100, zs, 128)
    b, _ = tube(lambda z: 0.107, zs, 128)
    d = g.surface_distance(a, b, g.triangulate(q), n=4000)
    assert d["chamfer_distance_mm"] == pytest.approx(7, abs=0.1)
    assert d["hausdorff_max_mm"] == pytest.approx(7, abs=0.15)


def test_closest_point_against_brute_force():
    rng = np.random.default_rng(0)
    v, q = tube(lambda z: 0.1 + 0.03 * np.sin(9 * z), np.linspace(0, 1, 40), 48)
    t = g.triangulate(q)
    p = v[rng.integers(0, len(v), 50)] + rng.normal(0, 0.01, (50, 3))
    tri, bary, d = g.closest_on_mesh(p, v, t)
    hit = (bary[..., None] * v[t[tri]]).sum(1)
    assert np.allclose(np.linalg.norm(hit - p, axis=1), d, atol=1e-9)
    r = rng.dirichlet([1, 1, 1], 300)
    dense = np.einsum("rk,tkc->trc", r, v[t]).reshape(-1, 3)
    brute = np.array([np.linalg.norm(dense - x, axis=1).min() for x in p])
    assert (d <= brute + 1e-9).all() and np.abs(d - brute).max() < 1.5e-3


# ------------------------------------------------------------ clipping and neck stitch

def test_clip_ring_lies_on_the_plane_and_uv_follows():
    v, q = tube(lambda z: 0.05, np.linspace(0, 0.3, 16), 40)
    n = g.collar_normal(25)
    o = np.array([0, 0, 0.151])
    V, P, UV, old = g.clip_mesh(v, q, uv_of(v, q), o, n)
    s = (V - o) @ n
    assert s.min() > -1e-9
    loops = [l for l in g.ordered_loops(g.boundary_edges(P)) if np.abs(s[l]).max() < 1e-9]
    assert len(loops) == 1 and (old[loops[0]] == -1).all()
    want = np.concatenate(uv_of(V, P))
    assert np.allclose(np.concatenate(UV), want, atol=1e-9)


def synthetic_pair():
    """Head: narrow neck widening to a jaw and to a bib. Body: thicker neck, other ring count, wide shoulders."""
    hz = np.linspace(-0.25, 0.10, 71)
    hv, hq = tube(lambda z: 0.048 + 1.6 * max(z + 0.10, 0) ** 1.5 + 2.2 * max(-0.13 - z, 0) ** 1.3, hz, 96)
    bz = np.linspace(-1.5, 0.10, 161)
    bv, bq = tube(lambda z: 0.060 + 1.2 * max(z + 0.09, 0) ** 1.5 + min(2.0 * max(-0.13 - z, 0) ** 1.2, 0.10), bz, 40)
    top, bot = len(bz) * 40 - 40, 0
    bq += [list(range(top, top + 40)), list(range(bot, bot + 40))[::-1]]
    return ({"verts": hv, "polys": hq, "uv": uv_of(hv, hq)}, {"verts": bv + [0, 0, 1.6], "polys": bq, "uv": uv_of(bv, bq)})


def check_stitch(head, body, eye_head, eye_body, max_crease=25.0):
    mesh, m = g.stitch_neck(head, body, eye_head, eye_body)
    v, p = mesh["verts"], mesh["polys"]
    assert m["neck_seam_gap_mm"] == 0.0 and m["open_edges_at_seam"] == 0 and m["degenerate_triangles"] == 0
    assert np.isfinite(v).all()
    # Consistent winding: no directed edge is used twice, neither in the strip nor against its neighbours.
    e = g.poly_edges(p)
    assert len(np.unique(e, axis=0)) == len(e)
    # The head above the blend band is the original head, only translated.
    assert m["head_vertices_kept_exact"] == m["head_vertices_above_band"] > 0
    assert m["max_move_above_band_mm"] < 1e-6 and m["head_scale"] == 1.0
    # Smooth normals across the seam.
    assert m["band_dihedral_deg"]["after_max"] < max_crease
    # Faces of the welded strip look outwards.
    fr, nb = mesh["frame"], mesh["head_vertex_start"]
    strip = [q for q in p if min(q) < nb <= max(q)]
    assert len(strip) > 50
    for q in strip:
        a, b, c = v[q[:3]]
        out = (a + b + c) / 3 - fr.o
        assert np.cross(b - a, c - a) @ (out - (out @ fr.n) * fr.n) > 0
    return mesh, m


def test_stitch_synthetic_necks():
    head, body = synthetic_pair()
    v = body["verts"]
    # This made-up shoulder has a sharp crease of its own; the join must not be sharper than that.
    crease = g.dihedral_deg(v, body["polys"], (np.hypot(v[:, 0], v[:, 1]) < 0.1) & (v[:, 2] > 1.4) & (v[:, 2] < 1.6)).max()
    mesh, m = check_stitch(head, body, 0.0, 1.6, crease)
    assert m["raw_ring_mismatch_mm"]["mean"] == pytest.approx(12, abs=2.5)  # radii 48 and 60 mm
    # Negative control: a missing strip face must show up as open edges.
    nb = mesh["head_vertex_start"]
    k = next(i for i, q in enumerate(mesh["polys"]) if min(q) < nb <= max(q))
    before = len(g.boundary_edges(mesh["polys"]))
    assert len(g.boundary_edges(mesh["polys"][:k] + mesh["polys"][k + 1:])) == before + 3


@pytest.mark.skipif(not GNM, reason="GNM topology not cached")
def test_stitch_gnm_topology_on_the_public_rig(body):
    z = np.load(GNM[-1])
    p = z["template_vertex_positions"].astype(float)
    hv = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
    eyes = hv[z["vertex_groups"][list(z["vertex_group_names"]).index("eyes")] > 0.5]
    tri_uv = body["uv"][body["uv_faces"]].astype(float)
    mesh, _ = check_stitch({"verts": hv, "polys": z["quads"].tolist(), "uv": list(z["quad_uvs"].astype(float))},
                           {"verts": body["verts"], "polys": body["faces"].tolist(), "uv": list(tri_uv)},
                           (eyes[:, 2].min() + eyes[:, 2].max()) / 2, body["joints"][[122, 124], 2].mean())
    st = np.concatenate([u[:, :2] for u in mesh["uv"]])
    assert st.min() >= 0 and st.max() <= 1


# ------------------------------------------------------------ canonical A-pose

def test_canonical_params_keep_only_the_body():
    q = g.canonical_pose_params(np.arange(1.0, g.N_PARAMS + 1))
    assert (q[:130] == 0).all() and (q[130:] == np.arange(131.0, 205.0)).all()
    with pytest.raises(ValueError):
        g.canonical_pose_params(np.zeros(133))


def test_axis_conversion():
    assert np.allclose(g.mhr_to_blender([0, 1, 0]), [0, 0, 1]) and np.allclose(g.mhr_to_blender([0, 0, 1]), [0, -1, 0])


def test_apose_on_the_public_rig(rig, body):
    m = g.apose_metrics(body["verts"], body["joints"])
    for s in "lr":
        assert m[f"{s}_arm_abduction_deg"] == pytest.approx(38, abs=0.1)
        assert abs(m[f"{s}_arm_forward_deg"]) < 0.1
        assert m[f"{s}_foot_lowest_mm"] < 2
        assert m[f"{s}_leg_abduction_deg"] == pytest.approx(2.6, abs=0.1)
        assert m[f"{s}_leg_back_deg"] == pytest.approx(2.0, abs=0.1)
        assert abs(m[f"{s}_thigh_back_deg"] - m[f"{s}_leg_back_deg"]) < 0.3  # straight knee in side view
    assert m["ground_z_mm"] == pytest.approx(0, abs=1e-6)
    assert m["max_left_right_joint_asymmetry_mm"] < 0.1
    assert abs(m["spine_lateral_tilt_deg"]) < 0.1 and abs(m["spine_sagittal_tilt_deg"]) < 5
    assert abs(m["facing_yaw_error_deg"]) < 0.1
    assert body["joints"][g.J["l_shoulder"], 0] > 0 > body["joints"][g.J["r_shoulder"], 0]  # subject-left is +X


def test_solved_legs_keep_the_soles_flat(rig, body):
    run, _ = rig
    zero, _ = g.ground_and_centre(*run(np.zeros(45), g.canonical_pose_params(body["pred"])))
    for v in (zero, body["verts"]):
        for sx in (-1, 1):
            foot = v[(v[:, 0] * sx > 0) & (v[:, 2] < 0.03)]
            heel, toe = foot[foot[:, 1] > np.quantile(foot[:, 1], .9)], foot[foot[:, 1] < np.quantile(foot[:, 1], .1)]
            assert heel[:, 2].min() < 0.004 and toe[:, 2].min() < 0.012


def test_apose_keeps_bone_lengths_and_ignores_the_predicted_pose(rig, body):
    run, _ = rig
    posed = run(np.zeros(45), body["pred"], True)[1]
    bone = lambda j, a, b: np.linalg.norm(j[g.J[a]] - j[g.J[b]])
    for a, b in (("l_shoulder", "l_elbow"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")):
        assert bone(posed, a, b) == pytest.approx(bone(body["joints"], a, b), abs=1e-4)
    other = body["pred"].copy()
    other[:130] = np.random.default_rng(9).normal(0, 0.2, 130)
    assert np.allclose(norm.pose_body(run, np.zeros(45), other)[1], body["verts"], atol=1e-5)


def test_pose_stage_checks_the_network_mesh(rig, body, tmp_path):
    run, r = rig
    raw = tmp_path / "raw"
    raw.mkdir()
    v = run(np.zeros(45), body["pred"])[0]
    cam = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)  # Blender frame -> the network's y-down, z-forward frame
    (raw / "inference.json").write_text(json.dumps({"mhr_model_path": RIG}))
    a = types.SimpleNamespace(raw=str(raw), apose=str(tmp_path / "apose.npz"))
    arrays = {"shape_params": np.zeros(45), "mhr_model_params": body["pred"], "faces": r["faces"]}
    np.savez(raw / "mhr_result.npz", pred_vertices=cam, **arrays)
    norm.stage_pose(a)
    assert np.allclose(np.load(a.apose)["verts"], body["verts"], atol=1e-5)
    np.savez(raw / "mhr_result.npz", pred_vertices=cam + 0.01, **arrays)
    with pytest.raises(SystemExit):
        norm.stage_pose(a)


# ------------------------------------------------------------ clothing distortion

def test_identical_bodies_have_no_distortion(body):
    out = dist.compare(body, body, 2000)[0]
    assert all(r["delta_pct"] == 0 for r in out["measurements"].values())
    assert out["surface"]["full_body"]["hausdorff_max_mm"] < 1e-3
    for seed in range(4):
        p = g.sample_surface(body["verts"], body["faces"], 10000, seed)
        assert g.closest_on_mesh(p, body["verts"], body["faces"])[2].max() < 1e-6


def test_known_widening_is_measured(body, tmp_path):
    wide = {**body, "verts": body["verts"] * [1.05, 1.05, 1], "joints": body["joints"] * [1.05, 1.05, 1]}
    out, vf, vl, signed = dist.compare(body, wide, 2000)
    m = {k: r["delta_pct"] for k, r in out["measurements"].items()}
    for k in ("shoulder_width_cm", "chest_circumference_cm", "waist_circumference_cm", "hip_circumference_cm",
              "thigh_circumference_cm"):
        assert m[k] == pytest.approx(5, abs=0.05), k
    assert m["height_cm"] == pytest.approx(0, abs=1e-3)
    assert m["total_volume_liters"] == pytest.approx(10.25, abs=0.05)
    assert out["signed_normal_offset_mm"]["p95"] > 0
    dist.draw(str(tmp_path / "d.png"), body["faces"], vf, vl, signed, out)
    assert (tmp_path / "d.png").stat().st_size > 50_000


def test_uniform_scale_is_removed_by_height_normalisation(body):
    big = {**body, "verts": body["verts"] * 1.03, "joints": body["joints"] * 1.03}
    out = dist.compare(body, big, 2000)[0]
    assert out["measurements"]["chest_circumference_cm"]["delta_pct"] == pytest.approx(3, abs=0.02)
    assert abs(out["measurements"]["chest_circumference_cm"]["delta_pct_height_normalised"]) < 0.01
    assert out["surface"]["body_without_head"]["hausdorff_max_mm"] < 0.01


def test_body_measures_are_plausible_for_an_adult(body):
    m = g.body_measurements(body["verts"], body["joints"], body["faces"], body["arm_mask"])
    assert 150 < m["height_cm"] < 200 and 45 < m["total_volume_liters"] < 120
    assert m["waist_circumference_cm"] < m["hip_circumference_cm"]
    assert 40 < m["thigh_circumference_cm"] < 80


# ------------------------------------------------------------ body skin

def test_seam_colour_profile_is_periodic_and_exact_for_constants():
    skin = pytest.importorskip("trackb_skin")
    th = np.random.default_rng(0).uniform(-np.pi, np.pi, 800)
    f = skin.seam_profile(th, np.tile([60.0, 15, 20], (800, 1)))
    assert np.allclose(f(np.linspace(-np.pi, np.pi, 9)), [60, 15, 20], atol=1e-3)
    f = skin.seam_profile(th, np.cos(th)[:, None])
    assert np.allclose(f(np.array([-np.pi])), f(np.array([np.pi])), atol=1e-9)
    assert f(np.array([0.0]))[0, 0] > 0.9 > -0.9 > f(np.array([np.pi]))[0, 0]


def test_texture_sampling_has_v_up():
    skin = pytest.importorskip("trackb_skin")
    img = np.linspace(0, 1, 64, dtype=np.float32)[:, None].repeat(64, 1)  # bright at the bottom row
    s = skin.sample(img, np.array([[0.5, 0.02], [0.5, 0.98]]))[:, 0]
    assert s[0] > 0.95 and s[1] < 0.05


def test_texel_size_is_measured_along_both_axes():
    skin = pytest.importorskip("trackb_skin")
    xyz = np.array([[[0, 0, 0], [0.02, 0, 0], [0, 0.03, 0]]])  # 20 mm over 100 texels, 30 mm over 50 texels
    px = np.array([[[5.0, 5], [105, 5], [5, 55]]])
    assert np.allclose(skin.texel_size_mm(xyz, px), [[0.2, 0.6]])


def test_body_skin_keeps_fine_detail_at_the_seam(tmp_path):
    """Regression: the body was smooth below the seam, so the neck's skin texture ended in a visible line."""
    skin = pytest.importorskip("trackb_skin")
    fr = types.SimpleNamespace(split=lambda p: (np.arctan2(p[:, 1], p[:, 0]), np.full(len(p), .05), p[:, 2] * 0 - .02))
    v = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    t = np.array([[0, 1, 2], [0, 2, 3]])
    th = np.linspace(-3, 3, 200)
    vals = {"albedo": np.tile([0.45, 0.25, 0.17], (200, 1)), **{k: np.full((200, 1), x) for k, x in skin.TARGET.items()}}
    skin.paint_body(v, t, uv[t], np.full((127, 3), 5.0), fr, th, vals, str(tmp_path), 1024)
    import cv2
    lab = skin.c.lin_to_lab(skin.read_map(str(tmp_path / "body_albedo.png"), True))[..., 0]
    ppm = 1024 / 100
    band = cv2.GaussianBlur(lab, (0, 0), 0.7 * ppm) - cv2.GaussianBlur(lab, (0, 0), 1.4 * ppm)
    assert 0.1 < band[50:-50, 50:-50].std() < 0.3  # Gate 1 neck: 0.17
    n = cv2.imread(str(tmp_path / "body_macro_normal.png"), -1)[..., ::-1] / 65535 * 2 - 1
    tilt = np.degrees(np.arccos(np.clip(n[..., 2], -1, 1)))
    assert 0.2 < np.median(tilt) < 5
