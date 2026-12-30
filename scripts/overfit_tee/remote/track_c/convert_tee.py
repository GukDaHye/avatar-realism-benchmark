#!/usr/bin/env python3
"""Photo pair -> settled, textured overfit tee (Track C). One process: pattern, Warp XPBD, occlusion, textures, web GLB.

  convert_tee.py --mode mode1|mode2 --staged <dir> --out <dir> [--once]

Reads only what run_case.py staged for this mode. The pipeline runs twice: cold (process start and kernel compilation included)
and warm. Outputs: settled.npz (mesh, pattern, solver state for Phase 2.5), textures/, plain.glb, convert.json, inputs_read.json.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
READ, FORBIDDEN = {}, ()


def audit(event, args):
    """Every open() of a data file. In Mode 1 a path that belongs to the back photo raises instead of opening."""
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = os.fsdecode(args[0])
    if any(k in p for k in FORBIDDEN):
        raise PermissionError(f"Mode 1 must not touch {p}")
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".json", ".npz", ".npy")) and "/envs/" not in p and "w" not in str(args[1] or ""):
        READ[os.path.realpath(p)] = READ.get(os.path.realpath(p), 0) + 1


sys.addaudithook(audit)
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402

if not os.environ.get("HOME", "").startswith(GB):  # Warp and Blender write caches below HOME
    raise SystemExit("source /home/higgs/garment-tee-bench/.env first")
import cloth  # noqa: E402
import finish as fi  # noqa: E402
import pattern as pt  # noqa: E402

CHEST_PAD = 0.0125  # m of extra collider clearance over the front of the bust
PRINT_STIFFNESS = 8.0  # bending factor of the printed cloth: an ink film stiffens jersey, so print does not fold as finely
LEVEL0, LEVEL1 = dict(frames=60, substeps=64, iterations=24), dict(frames=24, substeps=64, iterations=24)


def load_inputs(mode, d):
    rgb = lambda n: np.asarray(Image.open(os.path.join(d, n)).convert("RGB")).astype(np.float32) / 255
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    fr = fi.photo_frame(meta["front"])
    ink = np.asarray(Image.open(os.path.join(d, "front_ink_mask_2k.png")).convert("RGB")).astype(np.float32) / 255
    photos = {"front": (rgb("front_delit_2k.png"), fr), "front_ink": (ink, fr)}
    if mode == "mode1":
        photos["back"] = (rgb("mode1_inferred_back_2k.png"), fr)
    else:
        photos["back"] = (rgb("back_delit_2k.png"), fi.photo_frame(meta["back"]))
    return photos, meta


class Pipeline:
    def __init__(self):
        wp.config.quiet = True
        wp.init()
        self.dev = wp.get_device("cuda:0")
        with open(f"{GB}/outputs/mannequin/mannequin_landmarks.json") as f:
            self.lm = json.load(f)["presets"]["base"]
        z = np.load(f"{GB}/outputs/mannequin/mannequin_presets.npz")
        q = z["quads"]
        self.v, self.q = z["base"].astype(float), q[z["skin_exterior"][q].all(1)]
        self.body = cloth.Body(self.v, self.q, self.dev, *self.zones())
        self.cache = {}

    def zones(self):
        """Friction is high only on neck and shoulder caps, the two places that carry the shirt. Extra air is prescribed in ONE place, the
        front of the bust: free cloth rests on it (measured 4.8 mm), the contract asks for 14 mm. All other air is what gravity leaves."""
        a, x, z = np.array(self.lm["shoulder_left"]["acromion_surface"]), np.abs(self.v[:, 0]), self.v[:, 2]
        self.carry = (z > a[2] - 0.030) & (x < a[0] + 0.045) & (z < 1.43)
        up = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
        zb = self.lm["rings"]["bust"]["center"][2]
        pad = CHEST_PAD * up((zb + 0.13 - z) / 0.07) * up((z - zb + 0.13) / 0.07) * up((0.175 - x) / 0.05) * (self.v[:, 1] < -0.02)
        return pad, np.where(self.carry, 3.0, 0.8)

    def tee(self, refine, hem, back, cfg, ink):
        k = (refine, hem, back)
        if k not in self.cache:
            P = pt.build(refine, hem, back)
            pr = fi.printed(P, ink)
            self.cache[k] = P, cloth.Tee(P, self.body, self.dev, None, cfg["substeps"], cfg["iterations"], 1 + (PRINT_STIFFNESS - 1) * pr), pr
        return self.cache[k]

    def seeded(self, P0, P1, S1, X, pr):
        X = pt.upsample(P0, P1, X)
        return pt.fold_seeds(P1, X, pt.vertex_normals(X, S1.T), 0.008, 6, calm=pr)

    def run(self, mode, staged):
        t, clock = time.time(), {}

        def lap(n):
            nonlocal t
            wp.synchronize_device(self.dev)
            clock[n], t = round(time.time() - t, 3), time.time()
        photos, meta = load_inputs(mode, staged)
        lap("load_photos")
        f = meta["front"]
        hem = f["hem_width"] / f["chest_width"]
        back = meta["back"]["chest_width"] / f["chest_width"] if mode == "mode2" else 1.0
        P0, S0, pr0 = self.tee(1, hem, back, LEVEL0, photos["front_ink"])
        P1, S1, pr1 = self.tee(2, hem, back, LEVEL1, photos["front_ink"])
        lap("pattern_and_constraints")
        X = pt.initial_shape(P0, self.lm["joints"]) + np.random.default_rng(1).normal(0, 2e-4, (P0["n"], 3))
        X = pt.fold_seeds(P0, X, pt.vertex_normals(X, S0.T), 0.020, calm=pr0)
        X, sp0 = S0.settle(X, LEVEL0["frames"], grow=12, level=1.0)
        lap("xpbd_coarse")
        X, sp1 = S1.settle(self.seeded(P0, P1, S1, X, pr1), LEVEL1["frames"], damp=((0, 0.2, 0.7, 1), (30, 6, 6, 40)), level=1.0)
        lap("xpbd_fine")
        strain = S1.strain(X)
        X, clear = fi.clear_skin(X, S1.T, self.body, self.dev, 0.0032, k=3, normals=pt.vertex_normals(X, S1.T))
        N = pt.vertex_normals(X, S1.T)
        wide, fold = (fi.fold_ao(X, S1.T, N, self.dev, r) for r in (0.12, 0.035))
        lap("clearance_and_ao")
        atlas = fi.Atlas(P1, self.dev)
        tex = fi.textures(P1, atlas, photos, wide, fold)
        lap("textures")
        web, web_clear = fi.web_mesh(P0, P1, X, N, atlas, self.body, self.dev)
        lap("web_mesh")
        return dict(P0=P0, P1=P1, S1=S1, X=X, N=N, atlas=atlas, tex=tex, web=web, ao=(wide, fold), ink_photo=photos["front_ink"], clock=clock, meta=meta,
                    stats=dict(settle_speed_p99_m_s=[sp0, sp1], strain_pct=strain, dense_clearance=clear, web_clearance=web_clear))


def main():
    global FORBIDDEN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["mode1", "mode2"])
    ap.add_argument("--staged", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.mode == "mode1":
        FORBIDDEN = ("tee_lettering_back", "back_delit", "back_cutout", "cutouts/back_mask", "back_outline", "gate1/tee_meta.json", "runs/mode2")
    kernels = f"{GB}/tmp/track_c_{a.mode}_kernels"  # empty kernel cache: the cold start contains the compilation
    shutil.rmtree(kernels, ignore_errors=True)
    wp.config.kernel_cache_dir = kernels
    os.makedirs(f"{a.out}/textures", exist_ok=True)
    try:
        pipe = Pipeline()
        r = pipe.run(a.mode, a.staged)
        images = encode(r, a.out)
        cold, cold_clock, warm, diff = time.time() - T0, r["clock"], None, None
        if not a.once:
            t = time.time()
            r2 = pipe.run(a.mode, a.staged)
            images = encode(r2, a.out)
            warm, diff, r = time.time() - t, float(np.abs(r2["X"] - r["X"]).max() * 1000), r2
    finally:
        shutil.rmtree(kernels, ignore_errors=True)
    save(a, pipe, r, images, dict(cold_start_sec=round(cold, 3), warm_infer_sec=None if warm is None else round(warm, 3), cold_stages_sec=cold_clock, warm_stages_sec=r["clock"], rerun_difference_max_mm=diff))


def encode(r, out):
    t = r["tex"]
    base = fi.jpeg(t["base2k"], 97)
    im = {"tee_base_color": (base, "image/jpeg"), "tee_orm": (fi.jpeg(t["orm"], 93), "image/jpeg"), "tee_jersey_normal": (fi.jpeg(fi.jersey_tile(), 95), "image/jpeg"),
          "tee_rib_normal": (fi.jpeg(fi.rib_tile(), 95), "image/jpeg"), "tee_sheen": (fi.jpeg((np.repeat(t["sheen"][::2, ::2, None], 3, 2) / fi.SHEEN), 93), "image/jpeg")}
    fi.write_glb(f"{out}/plain.glb", r["web"], im)
    return im


def save(a, pipe, r, images, timing):
    P, S, X, L = r["P1"], r["S1"], r["X"], r["atlas"].L
    t = r["tex"]
    for n, b in (("tee_base_color_4k.png", fi.png(t["base4k"])), ("tee_base_color_2k.png", fi.png(t["base2k"])), ("tee_orm.png", fi.png(t["orm"])), ("tee_sheen_weight.png", fi.png(t["sheen"])),
                 ("tee_jersey_normal.png", fi.png(fi.jersey_tile())), ("tee_rib_normal.png", fi.png(fi.rib_tile()))):
        with open(f"{a.out}/textures/{n}", "wb") as f:
            f.write(b)
    # Unwelded corner UVs for Blender, welded solver state for Phase 2.5.
    uv0, uv1 = [], []
    for n in fi.PIECES:
        sg = P["sign"][n]
        for lst, u in ((uv0, fi.to_px(L, n, P["flat"][n]) / fi.TEX), (uv1, P["flat"][n] * [1, -1] / (fi.RIB_TILE if n == "rib" else fi.JERSEY_TILE))):
            q = np.stack([u[:-1, :-1], u[:-1, 1:], u[1:, 1:], u[1:, :-1]], 2).reshape(-1, 4, 2)
            lst.append((q if sg > 0 else q[:, ::-1]) * [1, -1] + [0, 1])
    gap = np.linalg.norm(X - fi_closest(pipe, X), axis=1)
    acr = np.array(pipe.lm["shoulder_left"]["acromion_surface"])
    carry = (np.abs(X[:, 0]) < acr[0] + 0.045) & (X[:, 2] > acr[2] - 0.035) & (gap < 0.0052)
    ids = {f"grid_{n}": P["ids"][n] for n in fi.PIECES}
    np.savez_compressed(f"{a.out}/settled.npz", vertices=X, quads=P["quads"], piece=P["piece"], pieces=np.array(fi.PIECES), corner_uv=np.concatenate(uv0), corner_uv_knit=np.concatenate(uv1),
                        triangles=S.T, edges=S.e, edge_rest_m=S.l, edge_is_bias=S.diag, bend_factor=pt.vertex_tags(P) * (1 + (PRINT_STIFFNESS - 1) * fi.printed(P, r["ink_photo"])), anchor_mask=carry, skin_gap_m=gap, ao=r["ao"][0], **ids, **{f"flat_{n}": P["flat"][n] for n in fi.PIECES})
    g, s = P["grid"], P["size"]
    F, B = P["ids"]["front"], P["ids"]["back"]
    acro = [np.array(pipe.lm[f"shoulder_{k}"]["acromion_surface"]) for k in ("left", "right")]
    drop = [round(float(np.linalg.norm(X[F[-1, c]] - p)) * 100, 2) for c, p in ((-1, acro[0]), (0, acro[1]))]
    span, h = float(np.ptp(X[:, 0])), float(np.ptp(X[:, 2]))
    mid = F[int(g["ns"] * 0.9)]
    info = dict(mode=a.mode, chest_pad_mm=CHEST_PAD * 1000, print_bending_factor=PRINT_STIFFNESS, warp=wp.config.version, fabric=S.fab, contact_offset_mm=cloth.CONTACT * 1000, level0=LEVEL0, level1=LEVEL1, sim_vertices=P["n"], sim_quads=len(P["quads"]), sim_triangles=len(S.T),
                stretch_colours=len(S.ec) - 1, bending_colours=len(S.bc) - 1, welded_seam_edges=S.welded, seam_gap_max_mm=0.0, seam_gap_note="pieces share vertices along every seam", pinned_vertices=0,
                resting_on_neck_and_shoulders=int(carry.sum()), pattern_m={k: v for k, v in s.items()}, cap_height_m=P["cap_height"], drop_shoulder_beyond_acromion_cm=drop,
                worn_front_view={"span_over_height": round(span / h, 4), "chest_over_height": round(float(np.ptp(X[np.r_[mid, B[int(g['ns'] * 0.9)]], 0])) / h, 4), "hem_over_height": round(float(np.ptp(X[np.r_[F[0], B[0]], 0])) / h, 4)},
                photo_ratio={k: r["meta"]["front"][k] for k in ("width_height_ratio", "chest_width", "hem_width")}, web_triangles=int(sum(len(p["tri"]) for p in r["web"].values())),
                texel_density_px_per_mm_at_2048=t["density"], texture_bytes={k: len(v[0]) for k, v in images.items()}, ao_p5_p50_p95=[round(float(q), 3) for q in np.percentile(r["ao"][0], [5, 50, 95])],
                loaded_modules=sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")}), **timing, **r["stats"])
    with open(f"{a.out}/convert.json", "w") as f:
        json.dump(info, f, indent=1)
    with open(f"{a.out}/inputs_read.json", "w") as f:
        json.dump({"mode": a.mode, "how": "Python audit hook on open(); in Mode 1 forbidden paths raise", "forbidden_patterns": list(FORBIDDEN),
                   "inputs_read": {p: n for p, n in sorted(READ.items()) if "/outputs/track_c/" not in p}}, f, indent=1)
    if os.environ.get("TEE_STATS_JSON"):
        with open(os.environ["TEE_STATS_JSON"], "w") as f:
            json.dump({k: timing[k] for k in ("cold_start_sec", "warm_infer_sec")}, f)
    print(json.dumps({k: info[k] for k in ("cold_start_sec", "warm_infer_sec", "warm_stages_sec", "strain_pct", "drop_shoulder_beyond_acromion_cm", "worn_front_view", "settle_speed_p99_m_s", "dense_clearance", "web_clearance", "web_triangles", "rerun_difference_max_mm")}))


@wp.kernel
def closest(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    q = wp.mesh_query_point_no_sign(mesh, p[wp.tid()], 1.0)
    out[wp.tid()] = wp.mesh_eval_position(mesh, q.face, q.u, q.v)


def fi_closest(pipe, X):
    o = wp.zeros(len(X), dtype=wp.vec3, device=pipe.dev)
    wp.launch(closest, len(X), [pipe.body.mesh.id, wp.array(X.astype(np.float32), dtype=wp.vec3, device=pipe.dev)], [o], device=pipe.dev)
    return o.numpy()


if __name__ == "__main__":
    main()
