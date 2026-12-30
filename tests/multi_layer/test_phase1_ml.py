#!/usr/bin/env python3
"""Gate 1 hygiene and known-answer tests. On the H200, from the repo folder, after run_gate1.sh:
  envs/prep/bin/python tests/multi_layer/test_phase1_ml.py [--out-json f]
Runs the real ml_prep.py on the GPU three times (forced failures, SIGTERM); the jobs queue at /tmp/gpu_multilayer.lock."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

ROOT = "/home/higgs/multi-layer-bench"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGING = os.environ["GARMENT_STAGING_DIR"] = os.path.join(ROOT, "tmp", "inputs")
P1 = os.path.join(REPO, "scripts", "multi_layer", "remote", "phase1")
LOCK = os.path.join(REPO, "scripts", "multi_layer", "gpu_lock_h200.sh")
GATE = os.path.join(REPO, "outputs", "multi_layer", "gate1")
CUT = os.path.join(GATE, "cutouts")
sys.path[:0] = [P1, os.path.dirname(P1), os.path.join(REPO, "scripts", "overfit_tee", "remote", "phase1"), os.path.join(REPO, "scripts", "garment", "remote", "phase1"), os.path.join(REPO, "tests", "overfit_tee")]
import ml_guard  # noqa: E402,F401
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import fabric_presets as fp  # noqa: E402
import ml_gate1_metrics as gm  # noqa: E402
import ml_hygiene as hy  # noqa: E402
import ml_image as mi  # noqa: E402
import tee_image as ti  # noqa: E402
from hygiene import residuals, staged_job  # noqa: E402

CONTRACT = json.load(open(os.path.join(REPO, "specs", "multi_layer", "contract.json")))
NAMES = [f"{g}_{s}" for g in ("top", "bottom", "jacket") for s in ("front", "back")]
results, mutex = {}, threading.Lock()


def check(name, ok, value):
    with mutex:
        results[name] = {"ok": bool(ok), "value": value}
        print(("ok   " if ok else "FAIL ") + name, value, flush=True)


def run(root, out, *args, term=False):
    """Exit code, most files seen in staging, files left, stderr tail."""
    p = subprocess.Popen(["bash", LOCK, sys.executable, os.path.join(P1, "ml_prep.py"), "--samples", "assets/samples", "--out", out, *args], env={**os.environ, "ML_TEST_STAGING_DIR": root}, cwd=REPO,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    err, seen = [], 0
    t = threading.Thread(target=lambda: err.append(p.stderr.read()))
    t.start()
    while p.poll() is None:
        n = residuals(root)
        seen = max(seen, n)
        if n == 6 and term:
            time.sleep(1)
            subprocess.run(["pkill", "-TERM", "-f", f"ml_prep.py --samples assets/samples --out {out}"], check=False)
            term = False
        time.sleep(0.02)
    t.join()
    return p.returncode, seen, residuals(root), err[0][-300:]


def gpu_tests(tmp):
    def forced(stage):
        root = tempfile.mkdtemp(dir=tmp)
        code, seen, left, err = run(root, os.path.join(tmp, "o_" + stage), "--fail-at", stage)
        check(f"forced exception at {stage}: 6 photos were staged, then deleted", code != 0 and "forced failure" in err and seen == 6 and left == 0 and not os.listdir(root), {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})

    def term():
        root = tempfile.mkdtemp(dir=tmp)
        code, seen, left, _ = run(root, os.path.join(tmp, "o_term"), term=True)
        check("SIGTERM while running: deleted", code not in (0, None) and seen == 6 and left == 0, {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})
    ts = [threading.Thread(target=f, args=a) for f, a in ((forced, ("segment",)), (forced, ("delight",)), (term, ()))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def sweep_test(tmp):                                  # staged_job installs signal handlers: main thread only
    root = tempfile.mkdtemp(dir=tmp)
    dead = os.path.join(root, "ml_prep-000000-dead00-pid4194303")
    os.makedirs(dead)
    open(os.path.join(dead, "jacket_front.png"), "w").close()
    with staged_job("ml_prep_next", root):
        left = residuals(root)
    check("leftovers of a killed job are swept by the next job", left == 0 and not os.path.exists(dead), {"temp_input_residuals": left})
    env = {k: v for k, v in os.environ.items() if k != "HOME"} | {"HOME": "/home/higgs"}
    p = subprocess.run([sys.executable, os.path.join(P1, "ml_prep.py"), "--samples", "x", "--out", "x"], env=env, capture_output=True, text=True, cwd=REPO)
    check("ml_prep.py refuses to run with HOME outside the workspace", p.returncode != 0 and "refusing" in p.stderr, {"exit_code": p.returncode})


def synthetic_tests():
    """A drawn garment with known outline, light and colour goes through the same functions."""
    H, W = 700, 520
    y, x = np.mgrid[:H, :W].astype(np.float32)
    inside = np.zeros((H * 4, W * 4), np.uint8)
    cv2.fillPoly(inside, [np.array([[140, 80], [380, 80], [430, 640], [90, 640]]) * 4], 255)
    cov = cv2.resize(inside, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rng = np.random.default_rng(1)
    true = np.array([50.0, 12.0, 24.0], np.float32)
    light = 1 + 0.60 * (x - W / 2) / W + 0.12 * np.sin(x / 26)          # side light and soft folds
    Y = ti.ystar(true[0]) * light * (1 + 0.04 * rng.normal(size=(H, W)))
    lab = np.dstack([ti.lstar(Y), np.full((H, W), true[1]), np.full((H, W), true[2])]).astype(np.float32)
    rgb = mi.rgb_from_lab(lab) * cov[..., None] + 0.898 * (1 - cov[..., None])
    im8 = np.uint8(rgb * 255 + 0.5)
    sloppy = cv2.erode((cov > 0.5).astype(np.uint8), ti.disk(4)).astype(np.float32) * 2 - 1       # a SAM mask that is 4 px too small
    a, _ = mi.silhouette(im8, sloppy)
    err = np.abs(a - cov)
    check("outline of a drawn garment is found within 0.35 px although the SAM mask is 4 px too small", err.sum() / 1700 < 0.35, {"mean_edge_error_px": round(float(err.sum() / 1700), 3)})
    ext, good = mi.clean_edge(mi.LAB(im8), a > 0.5)
    out, cloth = mi.delight(ext, good, [], true)
    before, after = (ti.lr_delta(q[..., 0], cloth) for q in (mi.LAB(im8), out))
    med = np.median(out[cloth], 0)
    check("known side light is removed and the known colour comes back", abs(before) > 5 and abs(after) <= 0.05 and np.abs(med - true).max() < 0.5, {"lr_before": round(before, 2), "lr_after": round(after, 4), "lab": med.round(2).tolist()})
    ring = np.uint8(np.where((cv2.distanceTransform((a > 0.5).astype(np.uint8), cv2.DIST_L2, 5) < 4)[..., None] & (a > 0.5)[..., None], 215, im8))
    m = np.uint8(a * 255)
    none = np.zeros(a.shape, bool)
    h0, h1 = (gm.rim(mi.LAB(q)[..., 0], m, none) for q in (im8, ring))
    check("a planted pale 4 px fringe is detected", h1["pale_px_over_6L"] > 3000 and h1["worst_pale_stretch_dL"] > 8 > h0["worst_pale_stretch_dL"], {"clean": h0, "planted": h1})


def file_tests():
    met = json.load(open(f"{GATE}/preprocess_metrics.json"))
    rd = lambda n, f=-1: cv2.imread(f"{CUT}/{n}.png", f)
    need = [f"{n}_{k}" for n in NAMES for k in ("cutout_rgba", "delit_2k", "mask_2k")] + ["top_ink_mask_2k", "jacket_front_opening_mask_2k", "jacket_front_opening_mask", "jacket_front_lining_mask_2k", "jacket_front_shell_delit_2k", "bottom_front_waist_interior_mask_2k"]
    im = {n: rd(n) for n in need}
    bad = [n for n, q in im.items() if q is None or (n.endswith("2k") and min(q.shape[:2]) < 2048)]
    check("all textures and masks exist, 2K files have both sides at least 2048 px", not bad, {"files": len(need), "missing_or_small": bad})
    lr = {}
    for n in NAMES:                                   # measured again from the files, with a mask of its own
        L = ti.lab(im[f"{n}_delit_2k"][..., ::-1].astype(np.float32) / 255)[..., 0]
        on = im[f"{n}_mask_2k"] > 250
        on = cv2.erode(on.astype(np.uint8), ti.disk(6)) > 0
        for k in (["top_ink_mask_2k"] if n == "top_front" else ["jacket_front_opening_mask_2k"] if n == "jacket_front" else ["bottom_front_waist_interior_mask_2k"] if n == "bottom_front" else []):
            on &= cv2.dilate((im[k] > 8).astype(np.uint8), ti.disk(8)) == 0
        lr[n] = round(ti.lr_delta(L, on), 3)
    check("left-right dL* within 0.30 on all six textures (buttons included here)", all(abs(v) <= 0.30 for v in lr.values()), lr)
    mx = {n: round(float(im[f"{n}_delit_2k"].max()) / 255, 4) for n in NAMES[:2]}
    q97 = {n: round(float(cv2.imdecode(cv2.imencode(".jpg", im[f"{n}_delit_2k"], [cv2.IMWRITE_JPEG_QUALITY, 97])[1], 1).max()) / 255, 4) for n in NAMES[:2]}
    check("white tee albedo at most 0.88, also after JPEG quality 97", max(*mx.values(), *q97.values()) <= 0.88, {"png": mx, "jpeg_q97": q97})
    hid = {n: int(im[f"{n}_cutout_rgba"][im[f"{n}_cutout_rgba"][..., 3] == 0].any(1).sum()) for n in NAMES}
    check("no backdrop colour hidden under transparent pixels", not any(hid.values()), hid)
    star = {n: met["images"][n]["watermark_px_in_mask"] for n in NAMES[2:]}
    check("no watermark pixel in any mask, every garment is one piece", not any(v for q in star.values() for v in q.values()) and all(met["images"][n]["garment_pieces"] == 1 for n in NAMES[2:]), star)
    op, al, ln = im["jacket_front_opening_mask_2k"] > 127, im["jacket_front_mask_2k"] > 127, im["jacket_front_lining_mask_2k"] > 127
    shell = (al & ~op).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(shell)
    parts = sorted(st[1:, 4].tolist(), reverse=True)
    check("cutting the opening leaves exactly the left and the right front, joined nowhere", (op & (im["jacket_front_mask_2k"] == 0)).sum() == 0 and (ln & ~op).sum() < 50 and len(parts) >= 2 and parts[1] > 0.7 * parts[0] and sum(parts[2:]) < 50, {"opening_outside_garment_px": int((op & (im["jacket_front_mask_2k"] == 0)).sum()), "lining_outside_opening_px": int((ln & ~op).sum()), "shell_pieces_px": parts[:5], "opening_px": int(op.sum())})
    pre = json.load(open(f"{GATE}/fabric_presets.json"))["garments"]
    ok = {}
    for g, q in pre.items():
        c, p = CONTRACT["garments"][g], q["pbr"]
        ok[g] = c["roughness_range"][0] <= p["roughness"] <= c["roughness_range"][1] and c["sheen_weight_range"][0] <= p["sheen_weight"] <= c["sheen_weight_range"][1] and p["metallic"] <= c["metallic_max"] and max(p["sheen_tint_srgb"]) == 1.0
    check("roughness, sheen, metallic lie in the contract ranges; sheen tint has its largest channel at 1", all(ok.values()), ok)
    nm = {g: fp.measure(cv2.imread(f"{GATE}/{q['pbr']['normal_map']['file']}")[..., ::-1]) for g, q in pre.items()}
    size = [cv2.imread(f"{GATE}/{q['pbr']['normal_map']['file']}").shape for q in pre.values()]
    check("normal maps: 2048 px, no step at the tile border, mean direction straight up", all(s == (2048, 2048, 3) for s in size) and all(v["border_step_over_largest_inner_step"] <= 1.05 and max(abs(c - 127.5) for c in v["mean_rgb"][:2]) < 1.5 and v["mean_rgb"][2] > 230 for v in nm.values()), nm)
    c8 = {q["fabric"]: q["tip_drop_pct_of_length"] for q in json.load(open(f"{GATE}/preset_cantilever.json"))["overhang_8cm"]}
    check("Warp strips: tee sags more than trousers, trousers more than jacket, stiff zones least", c8["top"] > c8["bottom"] + 10 > c8["jacket"] + 20 and c8["jacket:shoulder_and_sleeve_head"] < 15 and c8["bottom:waistband"] < 25, c8)
    check("normal run left no input photo behind", met["temp_input_residuals"] == 0, met["temp_input_residuals"])


def server_tests():
    from importlib.metadata import distributions
    from test_phase1_tee import declared
    have = {d.metadata["Name"].lower().replace("_", "-"): d for d in distributions()}
    lic = [{"name": "facebook/sam2.1-hiera-large (weights)", "license": "Apache-2.0"}] + [{"name": n, "license": declared(d), "version": d.version} for n, d in sorted(have.items())]
    mods = json.load(open(f"{GATE}/preprocess_metrics.json"))["loaded_modules"]
    ok, iso = hy.isolation(CONTRACT["remote_isolation"]["foreign_ignored_patterns"])
    check("isolation_clean", ok, iso)
    ok, a = hy.license_audit(CONTRACT["license_policy"], lic, mods)
    check("license_audit_pass", ok, a)
    planted, _ = hy.license_audit(CONTRACT["license_policy"], lic + [{"name": "easydict", "license": "LGPL-3.0"}], mods + ["igl"])
    check("the licence audit fails when a banned package is planted", not planted, {"pass": planted})
    native = sorted(x for d in have.values() for x in {str(f) for f in d.files or []} if any(w in x.lower() for w in ("libavcodec", "libavformat", "libavutil", "libsw", "libx264")))
    results["info: bundled LGPL libraries"] = {"ok": True, "value": {"files": native, "note": "FFmpeg (LGPL-2.1) comes inside the opencv-python-headless wheel; only still images are read and written, it is never called."}}


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tmp")) as tmp:
        sweep_test(tmp)
        ts = [threading.Thread(target=f, args=a) for f, a in ((gpu_tests, (tmp,)), (synthetic_tests, ()), (file_tests, ()), (server_tests, ()))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    left = [d for d in os.listdir(STAGING) if d.startswith("ml_prep")] if os.path.isdir(STAGING) else []
    check("real staging folder is empty at the end", residuals() == 0 and not left, {"temp_input_residuals": residuals(), "folders": left})
    tests = {k: v for k, v in results.items() if not k.startswith("info")}
    failed, expected = [k for k, v in tests.items() if not v["ok"]], 22
    if len(tests) != expected:                        # a crashed thread must not pass silently
        failed.append(f"{len(tests)} of {expected} checks ran")
    get = lambda k: results.get(k, {}).get("ok", False)
    out = {"gate_verdict": None, "tests": expected, "ok": sum(v["ok"] for v in tests.values()), "failed": failed, "temp_input_residuals": residuals(), "isolation_clean": get("isolation_clean"), "license_audit_pass": get("license_audit_pass"),
           "seconds": round(time.time() - t0, 1), "checks": results}
    if "--out-json" in sys.argv:
        with open(sys.argv[sys.argv.index("--out-json") + 1], "w") as f:
            json.dump(out, f, indent=1)
    print(f"{out['ok']}/{expected} checks ok in {out['seconds']} s; failed: {failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
