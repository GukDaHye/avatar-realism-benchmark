#!/usr/bin/env python3
"""Gate 1 hygiene, Mode 1 isolation and known-answer tests. On the H200, from the repo folder:
  envs/prep/bin/python tests/overfit_tee/test_phase1_tee.py [--out-json f]
Runs the real tee_prep.py (SAM 2.1 on the GPU, one job at a time under /tmp/gpu_tee.lock)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = "/home/higgs/garment-tee-bench"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGING = os.path.join(ROOT, "tmp", "inputs")
os.environ["GARMENT_STAGING_DIR"] = STAGING
P1 = os.path.join(REPO, "scripts", "overfit_tee", "remote", "phase1")
LOCK = os.path.join(REPO, "scripts", "overfit_tee", "gpu_lock_h200.sh")
GATE = os.path.join(REPO, "outputs", "overfit_tee", "gate1")
FRONT, BACK = (os.path.join(REPO, "assets", "samples", f"tee_lettering_{s}.jpg") for s in ("front", "back"))
sys.path[:0] = [P1, os.path.join(REPO, "scripts", "garment", "remote", "phase1")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tee_gate1_metrics as gm  # noqa: E402
import tee_image as ti  # noqa: E402
from hygiene import residuals, staged_job  # noqa: E402

results, mutex = {}, threading.Lock()


def check(name, ok, value):
    with mutex:
        results[name] = {"ok": bool(ok), "value": value}
        print(("ok   " if ok else "FAIL ") + name, value, flush=True)


# Runs tee_prep.py with an audit hook that writes down every file Python opens or lists.
AUDIT = """import runpy, sys
log = open(sys.argv[1], "w"); script = sys.argv[2]; sys.argv = sys.argv[2:]
def hook(e, a):
    if e in ("open", "os.listdir", "os.scandir", "shutil.copyfile", "subprocess.Popen"):
        log.write(e + " " + " ".join(map(str, a[:2])) + chr(10)); log.flush()
sys.addaudithook(hook); sys.path.insert(0, script.rsplit("/", 1)[0]); runpy.run_path(script, run_name="__main__")"""


def run(root, out, *args, script=os.path.join(P1, "tee_prep.py"), audit=None, term=False, cwd=REPO):
    """Exit code, most files seen in staging, files left, folder names seen, stderr tail."""
    cmd = [sys.executable, "-c", AUDIT, audit, script] if audit else [sys.executable, script]
    p = subprocess.Popen(["bash", LOCK, *cmd, "--out", out, *args], env={**os.environ, "GARMENT_STAGING_DIR": root}, cwd=cwd,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    err, seen, names = [], 0, set()
    t = threading.Thread(target=lambda: err.append(p.stderr.read()))
    t.start()
    while p.poll() is None:
        n = residuals(root)
        if n:
            seen, names = max(seen, n), names | {d.split("-")[0] for d in os.listdir(root)}
            if term:
                time.sleep(1)
                subprocess.run(["pkill", "-TERM", "-f", f"tee_prep.py --out {out}"], check=False)
                term = False
        time.sleep(0.02)
    t.join()
    return p.returncode, seen, residuals(root), sorted(names), err[0][-400:]


def gpu_tests(tmp):
    def forced(stage, mode, extra, files):
        root = tempfile.mkdtemp(dir=tmp)
        code, seen, left, names, err = run(root, os.path.join(tmp, "o_" + stage), "--mode", mode, "--front", FRONT, *extra, "--fail-at", stage)
        check(f"forced exception at {stage} ({mode}): photos were staged, then deleted", code != 0 and "forced failure" in err and seen == files and left == 0 and not os.listdir(root),
              {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left, "folder_prefix": names})

    def term():
        root = tempfile.mkdtemp(dir=tmp)
        code, seen, left, _, _ = run(root, os.path.join(tmp, "o_term"), "--mode", "mode2", "--front", FRONT, "--back", BACK, term=True)
        check("SIGTERM while running: deleted", code not in (0, None) and seen == 2 and left == 0, {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left})

    def mode1(name, prepare):
        tree = tempfile.mkdtemp(dir=tmp)              # a copy of the project in which the back photo is absent or unreadable
        for d in ("scripts/overfit_tee/remote/phase1", "scripts/garment/remote/phase1"):
            shutil.copytree(os.path.join(REPO, d), os.path.join(tree, d), ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(tree, "assets", "samples"))
        front = shutil.copy(FRONT, os.path.join(tree, "assets", "samples"))
        prepare(os.path.join(tree, "assets", "samples", "tee_lettering_back.jpg"))
        out, log = os.path.join(tree, "out"), os.path.join(tree, "audit.log")
        code, seen, left, names, err = run(STAGING, out, "--mode", "mode1", "--front", front, script=os.path.join(tree, "scripts/overfit_tee/remote/phase1/tee_prep.py"), audit=log, cwd=tree)
        lines = open(log).read().splitlines()
        touched = [x for x in lines if "tee_lettering_back" in x or "assets/samples" in x and "tee_lettering_front" not in x]
        rep = json.load(open(os.path.join(out, "mode1_run.json"))) if code == 0 else {}
        check(f"Mode 1 with the back photo {name}: succeeds, one photo staged and deleted", code == 0 and seen == 1 and left == 0 and rep.get("inputs_read") == ["front.jpg"] and names == ["tee_prep_mode1"],
              {"exit_code": code, "staged_files_seen": seen, "temp_input_residuals": left, "folder_prefix": names, "inputs_read": rep.get("inputs_read"), "stderr": "" if code == 0 else err})
        check(f"Mode 1 with the back photo {name}: no open or listing touches it", len(lines) > 100 and any("tee_lettering_front" in x for x in lines) and not touched, {"audited_events": len(lines), "touching_back_photo": touched})
        b, a, k = (gm.read(os.path.join(out, f), g) for f, g in (("mode1_inferred_back_2k.png", 1), ("mode1_inferred_back_mask_2k.png", 0), ("front_ink_mask_2k.png", 0)))
        q = gm.back_checks(b, a, k)
        c = q["letter_correlation"]
        check(f"Mode 1 with the back photo {name}: plain back without ink or ghost", q["mode1_back_dark_ink_bleed_pct"] == 0 and q["back_ghosting_pct"] == 0 and max(abs(c["same_side"]), abs(c["mirrored"])) < 0.05
              and max(abs(c["same_side_L_difference_under_letters"]), abs(c["mirrored_L_difference_under_letters"])) < 0.3, q)

    def unreadable(p):
        shutil.copy(BACK, p)
        os.chmod(p, 0)
    jobs = [lambda: forced("segment", "mode2", ["--back", BACK], 2), lambda: forced("delight", "mode1", [], 1), term, lambda: mode1("absent", lambda p: None), lambda: mode1("unreadable (chmod 000)", unreadable)]
    ts = [threading.Thread(target=j) for j in jobs]    # they queue at the GPU lock
    for t in ts:
        t.start()
        time.sleep(0.2)
    for t in ts:
        t.join()


def sweep_test(tmp):                                  # staged_job installs signal handlers: main thread only
    root = tempfile.mkdtemp(dir=tmp)
    dead = os.path.join(root, "tee_prep_mode2-000000-dead00-pid4194303")
    os.makedirs(dead)
    open(os.path.join(dead, "front.jpg"), "w").close()
    with staged_job("tee_prep_next", root):
        left = residuals(root)
    check("leftovers of a killed job are swept by the next job", left == 0 and not os.path.exists(dead), {"temp_input_residuals": left})


def cpu_tests(tmp):
    p = subprocess.run([sys.executable, os.path.join(P1, "tee_prep.py"), "--mode", "mode1", "--front", FRONT, "--back", BACK, "--out", tmp], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    check("Mode 1 refuses a back photo", p.returncode == 2 and "front photo only" in p.stderr, {"exit_code": p.returncode})
    # --- known answers of the numbers
    b, a, k = gm.read(f"{GATE}/cutouts/mode1_inferred_back_2k.png"), gm.read(f"{GATE}/cutouts/mode1_inferred_back_mask_2k.png", 0), gm.read(f"{GATE}/cutouts/front_ink_mask_2k.png", 0)
    m = k[:, ::-1, None] / 255.0
    ghost = gm.back_checks(np.uint8(b * (1 - 0.01 * m)), a, k)["letter_correlation"]
    ink = gm.back_checks(np.uint8(b * (1 - m) + 30 * m), a, k)
    check("planted 1 % mirrored ghost and planted mirrored letters are detected", ghost["mirrored"] < -0.2 and ghost["mirrored_L_difference_under_letters"] < -0.5 and ink["mode1_back_dark_ink_bleed_pct"] > 0.5,
          {"ghost_correlation": ghost["mirrored"], "ghost_dL": ghost["mirrored_L_difference_under_letters"], "ink_pct": ink["mode1_back_dark_ink_bleed_pct"]})
    c = gm.read(f"{GATE}/cutouts/front_cutout_rgba.png", -1)
    zero = np.zeros(c.shape[:2], np.uint8)
    d = cv2.distanceTransform((c[..., 3] > 127).astype(np.uint8), cv2.DIST_L2, 5)
    bad = c.copy()
    bad[(d > 0) & (d < 6), :3] = 205
    h, n = gm.halo(gm.lab8(bad)[..., 0], c[..., 3], k)
    h0, n0 = gm.halo(gm.lab8(c)[..., 0], c[..., 3], k)
    check("planted 6 px grey fringe is detected, the real cutout has none", h["worst_local_abs"] > 5 and n > 1000 and h0["worst_local_abs"] <= 1.5 and n0 == 0, {"planted": [h, n], "cutout": [h0, n0]})
    check("no backdrop colour hidden under transparent pixels", not c[c[..., 3] == 0].any(), {"non_black_transparent_px": int(c[c[..., 3] == 0].any(1).sum())})
    e = gm.ciede2000((50, 2.6772, -79.7751), (50, 0, -82.7485)), gm.ciede2000((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387))
    check("CIEDE2000 equals the published values 2.0425 and 1.2644", abs(e[0] - 2.0425) < 1e-3 and abs(e[1] - 1.2644) < 1e-3, [round(v, 4) for v in e])
    sq = ti.raster(np.array([[9.75, 9.5], [30.25, 9.5], [30.25, 29.5], [9.75, 29.5]]), (40, 40))
    check("anti-aliased outline lies within 0.15 px of the polygon", 0 <= (sq.sum() - 410) / 81 < 0.15, {"area": round(float(sq.sum()), 2), "exact_area": 410, "edge_offset_px": round(float((sq.sum() - 410) / 81), 3)})
    # a 0.45 px wide diagonal hairline, drawn at 16x and averaged down to photo pixels
    big = np.zeros((120 * 16, 120 * 16), np.uint8)
    cv2.line(big, (20 * 16, 100 * 16), (95 * 16, 22 * 16), 255, 7, cv2.LINE_AA)
    thin = cv2.GaussianBlur(cv2.resize(big, (120, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 0.6)
    cv = object.__new__(ti.Canvas)
    cv.t = np.array([400.0, 400.0])
    u = ti.upscale_ink(thin, cv)
    pieces = cv2.connectedComponents((u > 0.4).astype(np.uint8))[0] - 1
    width = float((u > 0.5).sum() / (np.hypot(75, 78) * ti.SCALE))
    check("a hairline thinner than a photo pixel stays one dark thin line", pieces == 1 and u.max() > 0.95 and width < 4.5, {"pieces": pieces, "peak_in_photo": round(float(thin.max()), 3), "peak_out": round(float(u.max()), 3), "mean_width_canvas_px": round(width, 2), "true_width_canvas_px": round(0.44 * ti.SCALE, 2)})
    # --- written files
    j = json.load(open(f"{GATE}/preprocess_metrics.json"))
    lr = {s: j[s]["lr_delta_L"]["delit"] for s in ("front", "back")}
    lr["mode1_back"] = j["mode1_back"]["delit"]["lr_delta_L"]
    mx = {s: gm.read(f"{GATE}/cutouts/{f}").max() / 255 for s, f in (("front", "front_delit_2k.png"), ("back", "back_delit_2k.png"), ("mode1_back", "mode1_inferred_back_2k.png"))}
    check("left-right dL* within 0.30 and albedo within 0.86 on all three textures", all(abs(v) <= 0.30 for v in lr.values()) and all(v <= 0.86 for v in mx.values()), {"lr_delta_L": lr, "albedo_max": {q: round(float(v), 4) for q, v in mx.items()}})
    size = {f: gm.read(f"{GATE}/cutouts/{f}", -1).shape for f in ("front_cutout_rgba.png", "front_delit_2k.png", "front_ink_mask_2k.png", "back_cutout_rgba.png", "back_delit_2k.png", "mode1_inferred_back_2k.png")}
    check("all six deliverables exist with both sides at least 2048 px", all(min(v[:2]) >= 2048 for v in size.values()), {q: list(v) for q, v in size.items()})


TORCH_CUDA = {"cuda-toolkit"} | {f"nvidia-{n}" for n in ("cublas", "cuda-cupti", "cuda-nvrtc", "cuda-runtime", "cudnn-cu13", "cufft", "cufile", "curand", "cusolver", "cusparse", "cusparselt-cu13", "nccl-cu13", "nvjitlink", "nvshmem-cu13", "nvtx")}


def declared(d):
    """Licence id of an installed package from its own metadata, with the usual spellings mapped to SPDX ids."""
    m = d.metadata
    t = m.get("License-Expression") or (m.get("License") or "").split("\n")[0] or " ".join(x.split("::")[-1].strip() for x in m.get_all("Classifier") or [] if x.startswith("License"))
    u = t.lower()
    if "nvidia" in u or m["Name"].startswith("nvidia-") or m["Name"] == "cuda-toolkit":      # approved for PyTorch's own CUDA wheels only
        return "NVIDIA-CUDA-Runtime" if m["Name"] in TORCH_CUDA else f"NVIDIA, not a PyTorch CUDA wheel: {t}"
    for ids in ("MIT-CMU", "MPL-2.0", "Apache-2.0", "BSD-3-Clause", "PSF"):
        if ids.lower() in u:
            return ids
    return "Apache-2.0" if "apache" in u else "MIT" if "mit" in u else "BSD-3-Clause" if "bsd" in u or "enthought" in u else t or None


def server_tests(tmp):
    from importlib.metadata import distributions
    have = {d.metadata["Name"].lower().replace("_", "-"): d for d in distributions()}
    lic = [{"name": "facebook/sam2.1-hiera-large (weights)", "license": "Apache-2.0"}] + [{"name": n, "license": declared(d), "version": d.version} for n, d in sorted(have.items())]
    mods = json.load(open(f"{GATE}/preprocess_metrics.json"))["loaded_modules"]
    req = os.path.join(tmp, "req.json")
    json.dump({"licenses": lic, "loaded_modules": mods}, open(req, "w"))
    code = f"""import json, sys
sys.path[:0] = ["{REPO}/scripts/overfit_tee/remote", "{REPO}/scripts/garment/remote"]
import verify_tee_metrics as v
q = json.load(open("{req}")); pol = json.load(open("{REPO}/specs/overfit_tee/contract.json"))["license_policy"]
print("RES" + json.dumps({{"iso": v.isolation(), "lic": v.license_audit(pol, q)}}))"""
    p = subprocess.run([os.path.join(ROOT, "tools", "bin", "render-python"), "-c", code], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    line = [x for x in p.stdout.splitlines() if x.startswith("RES")]
    q = json.loads(line[0][3:]) if line else {"iso": [False, p.stderr[-500:]], "lic": [False, p.stderr[-500:]]}
    check("isolation_clean", q["iso"][0], q["iso"][1])
    a = q["lic"][1]
    check("license: no banned package, non-commercial, or Korea-excluded entry", a.get("banned_found") == [] and a.get("license_flags") == [], {k: a.get(k) for k in ("banned_found", "license_flags")})
    check("license_audit_pass (every licence is on the contract's allow list)", q["lic"][0], a)
    native = sorted(x for d in have.values() for x in {str(f) for f in d.files or []} if any(w in x.lower() for w in ("libavcodec", "libavformat", "libavutil", "libsw", "libqt", "libx264")))
    results["info: bundled LGPL libraries"] = {"ok": True, "value": {"files": native, "note": "FFmpeg (LGPL-2.1) comes inside the opencv-python-headless wheel. The pipeline reads and writes still images only and never calls it. "
                                              "Shipping the wheel in a product needs the LGPL notice, or an OpenCV build without FFmpeg."}}


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "tmp")) as tmp:
        ts = [threading.Thread(target=f, args=(tmp,)) for f in (gpu_tests, cpu_tests, server_tests)]
        sweep_test(tmp)
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    left = [d for d in os.listdir(STAGING) if d.startswith("tee_prep")] if os.path.isdir(STAGING) else []
    check("real staging folder is empty at the end", residuals() == 0 and not left, {"temp_input_residuals": residuals(), "folders": left})
    tests = {k: v for k, v in results.items() if not k.startswith("info")}
    failed = [k for k, v in tests.items() if not v["ok"]]
    out = {"gate_verdict": None, "tests": len(tests), "ok": len(tests) - len(failed), "failed": failed, "temp_input_residuals": residuals(),
           "isolation_clean": results.get("isolation_clean", {}).get("ok"), "license_audit_pass": results.get("license_audit_pass (every licence is on the contract's allow list)", {}).get("ok"), "seconds": round(time.time() - t0, 1), "checks": results}
    if "--out-json" in sys.argv:
        with open(sys.argv[sys.argv.index("--out-json") + 1], "w") as f:
            json.dump(out, f, indent=1)
    print(f"{out['ok']}/{out['tests']} checks ok in {out['seconds']} s")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
