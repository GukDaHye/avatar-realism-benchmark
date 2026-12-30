#!/usr/bin/env python3
"""Phase 3 known-answer and artifact tests. On the H200, from the repo folder, after run_phase3.sh and the browser capture. No GPU. The two parts are independent:
  envs/warp/bin/python -B tests/multi_layer/test_phase3_ml.py --part files   [--out-json f]
  render-python -B tests/multi_layer/test_phase3_ml.py --part metrics        [--out-json f]     positive controls of the penetration tests on MOVING frames (bpy)"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(REPO, "scripts", "multi_layer", "remote")
sys.path[:0] = [os.path.join(R, p) for p in ("phase3", "phase25", "phase2", "")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["files", "metrics"], required=True)
ap.add_argument("--out-json")
a = ap.parse_args()
O = f"{ml_guard.GB}/outputs/phase3"
W = f"{O}/work"
results = {}


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value, flush=True)


J = lambda p: json.load(open(p))
mm = lambda v: round(1000 * float(v), 4)


def files():
    import geom
    import glb as gl
    import layers as ly
    from motion import Motion
    # --- the stand-in for libigl, against values known by hand
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.0]])
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]])
    d2, _, C = geom.point_mesh_squared_distance(np.array([[0.5, 0.5, 1.5], [2.0, 0.5, 0.5], [2, 2, 2.0]]), V, F)
    check("closest_point_on_a_cube", np.allclose(d2, [0.25, 1, 3]) and np.allclose(C[2], 1), d2.round(6).tolist())
    m, L = geom.massmatrix(V, F), geom.cotmatrix(V, F)
    check("mass_matrix_sums_to_cube_area_and_laplacian_kills_linear_functions", abs(m.sum() - 6) < 1e-9 and abs(L.sum(1)).max() < 1e-12, float(m.sum()))
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1.0, 0]])
    check("cotangent_weight_of_a_right_triangle", np.isclose(geom.cotmatrix(tri, np.array([[0, 1, 2]]))[0, 1], 0.5) and np.isclose(geom.cotmatrix(tri, np.array([[0, 1, 2]]))[1, 2], 0), "0.5 / 0")
    check("igl_is_not_importable", subprocess.run([sys.executable, "-c", "import igl"], capture_output=True).returncode != 0, "envs/warp")
    # --- motion
    r = J(f"{W}/body_motion_report.json")
    arm, yaw = r["upper_arm_from_vertical_deg"], r["chest_yaw_deg_plus_is_left"]
    check("arm_peak_90_at_f04", abs(arm["F04"] - 90) < 0.5 and max(arm, key=arm.get) == "F04", arm["F04"])
    check("twist_peaks_25_at_f18_f22", abs(yaw["F18"] - 25) < 0.5 and abs(yaw["F22"] + 25) < 0.5, [yaw["F18"], yaw["F22"]])
    check("walk_legs_alternate", r["hip_flexion_deg_left"]["F10"] > 15 > -15 > r["hip_flexion_deg_right"]["F10"] and r["hip_flexion_deg_right"]["F14"] > 15, [r["hip_flexion_deg_left"]["F10"], r["hip_flexion_deg_right"]["F14"]])
    check("f00_is_the_frozen_mannequin", r["f00_minus_frozen_mannequin_max_mm"] == 0, 0.0)
    mo = Motion()
    # --- Arch A files
    body = gl.Glb(f"{W}/decoded/body.glb")
    joints = {n["name"] for n in body.j["nodes"]}
    man = J(f"{O}/cache/manifest.json")
    for n in ly.SOURCES:
        raw = open(f"{O}/glb/arch_a_{n}.glb", "rb").read(200_000)
        g = gl.Glb(f"{W}/decoded/arch_a_{n}.glb")
        P = [p["attributes"] for me in g.j["meshes"] for p in me["primitives"]]
        w = np.concatenate([g.read(p["WEIGHTS_0"]).astype(float) for p in P])
        spec = next(q["extras"]["springBones"] for q in g.j["nodes"] if "springBones" in q.get("extras", {}))
        own = [g.j["nodes"][i]["name"] for i in g.j["skins"][0]["joints"]]
        sp = {b["name"] for b in spec["bones"]}
        ok = b"KHR_draco_mesh_compression" in raw and w.shape[1] == 4 and np.abs(w.sum(1) - 1).max() < 0.02 and set(own) - sp <= joints and len(sp) > 0 and all(m["occlusionTexture"]["strength"] == 0.4 for m in g.j["materials"] if "occlusionTexture" in m) and len(g.j["animations"]) == 1
        check(f"arch_a_{n}_draco_skin_shares_body_joints_springs_clip_ao", ok, {"joints": len(own), "spring_bones": len(sp), "weight_sum_error": round(float(np.abs(w.sum(1) - 1).max()), 5)})
    z = np.load(f"{W}/a_jacket.npz")
    x = np.einsum("vk,kab,vb->va", z["W"], z["TT"][0][:, :3], np.c_[z["X"], np.ones(len(z["X"]))])
    check("bind_pose_returns_the_rest_shape", np.abs(x - z["X"]).max() < 1e-6, mm(np.abs(x - z["X"]).max()))
    ws = {}
    for i, o in (("top", "bottom"), ("top", "jacket"), ("bottom", "jacket")):                 # harmonised: cloth lying on cloth moves with it
        from scipy.spatial import cKDTree
        A, B = np.load(f"{W}/a_{i}.npz"), np.load(f"{W}/a_{o}.npz")
        d, k = cKDTree(B["X"]).query(A["X"])
        q = d < 0.012
        nb = len(mo.names)
        ws[f"{i}/{o}"] = round(float(np.percentile(0.5 * np.abs(A["W"][q][:, :nb] - B["W"][k[q]][:, :nb]).sum(1), 95)), 4)
    check("touching_layers_have_similar_weights_p95", max(ws.values()) < 0.30, ws)
    # --- Arch B cache
    for n in ly.OUTFIT:
        q = man["layers"][n]
        i16 = np.fromfile(f"{O}/cache/{q['cache']}", "<i2").reshape(24, -1, 3).astype(float)
        lo, hi = np.array(q["min"]), np.array(q["max"])
        e = np.abs(((i16 + 32768) / 65535 * (hi - lo) + lo) @ gl.YUP - np.load(f"{W}/b_{n}_web.npy")).max()
        t = np.fromfile(f"{O}/cache/{q['topology']}", "<u2")
        check(f"arch_b_{n}_int16_cache_decodes", e < 2e-5 and t.max() < q["points"] and os.path.getsize(f"{O}/cache/{q['cache']}") == 24 * q["points"] * 6, {"max_error_mm": mm(e), "points": q["points"], "mb": round(q["cache_bytes"] / 1e6, 3)})
    # --- masks
    for arch in "ab":
        M = J(f"{O}/glb/arch_{arch}_occlusion_masks.json")["layers"]
        ok, val = True, {}
        for n, l in M.items():
            g = gl.Glb(f"{W}/decoded/arch_{arch}_{n}.glb")
            T = [(g.read(p["attributes"]["POSITION"]), g.read(p["indices"]).reshape(-1, 3)) for me in g.j["meshes"] for p in me["primitives"]]
            c = np.concatenate([v[t].mean(1) for v, t in T])
            ok &= len(c) == l["web_triangle_count"] and all(np.linalg.norm(c[i] - p) < 1e-3 for i, p in l["web_probes"])
            val[n] = {k: int(sum(b for _, b in v["web_triangle_ranges"])) for k, v in l["hidden_by"].items()}
        check(f"arch_{arch}_mask_probes_match_the_shipped_files", ok, val)
    # --- browser
    B, C = J(f"{O}/web/r3f_dynamic.json")["methods"], J(f"{W}/browser_check.json")
    for m, d in B.items():
        c = d["triangles_drawn"]
        check(f"{m}_real_gpu_webgl2_60fps", "WebGL 2" in d["webgl_version"] and "swiftshader" not in d["renderer"].lower() and d["scene"]["ms_per_frame_median_of_runs"] < 1000 / 60 and len(d["scene"]["ms_per_frame_runs"]) >= 3, d["scene"]["ms_per_frame_runs"])
        check(f"{m}_jacket_off_restores_every_triangle_the_jacket_hid", c["jacket_off"]["top"] > c["all_on"]["top"] and c["jacket_off"]["bottom"] == c["full"]["bottom"] and c["all_on_again"] == c["all_on"], {k: c[k] for k in ("all_on", "jacket_off", "full")})
    c = B["arch_a_live"]["triangles_drawn"]
    check("untucked_tee_alone_is_complete", c["untucked_jacket_off"]["top_untucked"] == c["full"]["top"], c["untucked_jacket_off"])
    check("arch_a_springs_live_on_the_body_skeleton", all(l["spring_solver"] == "live in JS" and l["shares_body_skeleton"] and l["mask_probes_checked"] >= 0 for l in B["arch_a_live"]["layers"].values()), {k: l["spring_bones"] for k, l in B["arch_a_live"]["layers"].items()})
    check("browser_shows_the_cache_exactly", max(v["max_mm"] for v in C["arch_b_cache"].values()) < 0.05, C["arch_b_cache"])
    check("browser_shows_the_baked_clip_exactly", max(v["max_mm"] for v in C["arch_a_baked"].values()) < 0.05, {k: v["max_mm"] for k, v in C["arch_a_baked"].items()})
    S = J(f"{W}/live_springs.json")
    check("js_spring_solver_matches_the_python_solver_on_the_same_clip", max(v["js_minus_python_on_the_same_clip_max_mm"] for v in S.values()) < 3, {k: [v["js_minus_python_on_the_same_clip_max_mm"], "against baked", v["js_minus_baked_max_mm"]] for k, v in S.items()})
    # --- budgets and hygiene
    va, vb = J(f"{W}/vram_a.json"), J(f"{W}/vram_b.json")
    check("arch_a_build_uses_no_gpu", va["peak_vram_own_gb"] == 0, va["peak_vram_own_gb"])
    check("arch_b_leaves_no_vram", vb["residual_vram_own_mib"] == 0 and vb["peak_vram_own_gb"] > 0, [vb["peak_vram_own_gb"], vb["residual_vram_own_mib"]])
    L_ = J(f"{O}/license_audit_phase3.json")
    check("licence_audit_clean", L_["license_audit_pass"], {k: L_[k] for k in ("banned_packages_found", "banned_file_names_found", "used_but_not_on_allow_list")})
    import ml_hygiene as hy
    clean, iso = hy.isolation(J(os.path.join(REPO, "specs/multi_layer/contract.json"))["remote_isolation"]["foreign_ignored_patterns"])
    check("isolation_clean", clean, {k: iso[k] for k in ("new_home_entries", "changed_dotfiles", "own_files_in_system_temp")})
    left = [os.path.join(d, f) for d, _, fs in os.walk(f"{ml_guard.GB}/tmp/inputs") for f in fs]
    check("temp_input_residuals_0", not left, len(left))


def metrics():
    import measure as me
    vmm = me.vmm
    for w in ("a_web", "b_web", "a_dense", "b_dense", "a_live", "b_live", "a_untucked", "a_untucked_live"):
        r = J(f"{W}/measure_{w}.json")
        val = {n: [d["mean"], d["peak"], "raw", d["raw_unmasked"]["peak"]] for n, d in {**r["body"], **r["pairs"]}.items()}
        check(f"{w}_all_24_frames_below_0.05_pct", all(max(v[1], v[3]) < 0.05 for v in val.values()), val)
    # the same tests must FIND cloth that is pushed through, in the poses where it matters
    get = lambda n, k: tuple(np.asarray(q) for q in (me.web("a", n)[0][k].astype(float), me.web("a", n)[1]))

    def push(k, inner, outer, centre, radius, far, rim=False):
        (v, t), o = get(inner, k), get(outer, k)
        b = me.Posed(k)
        centre = np.array(centre, float)
        n = vmm.tri_normals(v, t)
        vn = np.zeros_like(v)
        for i in range(3):
            np.add.at(vn, t[:, i], n)
        near = np.argmin(np.linalg.norm(v - centre, axis=1))
        s = np.linalg.norm(v - v[near], axis=1) < radius
        body = b.v[np.argmin(np.linalg.norm(b.v[:, None] - v[s][None].mean(1), axis=2)[:, 0])]
        out = v[s].mean(0) - body
        out /= np.linalg.norm(out)
        u = v.copy()
        u[s] += far * out
        f = lambda x: vmm.inter_layer(b, (x, t), o, None, rim_allowance=rim, n=70_000)
        return f(v)["penetration_pct_raw_unmasked"], f(u)["penetration_pct_raw_unmasked"], int(s.sum())
    j = np.load(f"{W}/body_motion.npz")
    names = [str(x) for x in j["joint_names"]]
    r = push(4, "top", "jacket", me.MO[4][np.argmin(np.linalg.norm(me.MO[0] - [0.24, 0.0, 1.30], axis=1))], 0.05, 0.05)
    check("control_tee_sleeve_pushed_through_the_blazer_at_f04_is_found", r[0] < 0.05 < r[1], r)
    r = push(10, "top", "bottom", [0.12, -0.08, 0.93], 0.05, 0.04, True)
    check("control_tucked_hem_pushed_through_the_trousers_at_f10_is_found", r[0] < 0.05 < r[1], r)
    b = me.Posed(10)
    v, t = get("bottom", 10)
    s = (v[:, 0] > 0.02) & (v[:, 2] > 0.55) & (v[:, 2] < 0.65)
    c = v[s].mean(0)
    u = v.copy()
    u[s] = c + 0.75 * (v[s] - c)
    p0, p1 = (vmm.body_penetration(b, x, t, None)["penetration_pct_raw_unmasked"] for x in (v, u))
    check("control_trouser_leg_shrunk_into_the_thigh_at_f10_is_found", p0 < 0.05 < p1, [p0, p1])


files() if a.part == "files" else metrics()
bad = [k for k, v in results.items() if not v["ok"]]
print(f"{len(results) - len(bad)} of {len(results)} ok", bad)
if a.out_json:
    json.dump({"passed": len(results) - len(bad), "total": len(results), "failed": bad, "tests": results}, open(a.out_json, "w"), indent=1)
sys.exit(bool(bad))
