#!/usr/bin/env python3
"""Play the moving tee in real headless Chrome (WebGL2 on the GPU of this machine). Standard library only.

  serve_dynamic.py capture --dir outputs/overfit_tee/phase25 [--repeats 3] [--no-body]
  serve_dynamic.py serve   --dir outputs/overfit_tee/phase25      open the printed links in a browser

Every method and repeat gets a fresh browser; the order rotates, so that a slow moment of the machine does not hit one method only.
"""
import argparse
import http.server
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web_verify"))
from serve_and_capture import CHROME, LOOK, SOFTWARE, TYPES  # noqa: E402

METHODS = ["physics1_live", "physics2_cache", "physics1_baked"]
UP = {"target": [0, 1.10, 0.01], "span": 1.42}
WIDE = {"target": [0, 1.14, 0.01], "span": 1.62}
SHOTS = [{"name": f"f{k:02d}_{n}", "frame": k, "az": az, **(WIDE if k == 4 else UP)} for k in (4, 10, 18, 22) for n, az in (("front", -30 if k == 10 else 0), ("back", 180))]
CONFIG = {**LOOK, "fov": 40, "size": [1200, 1500], "timing_view": {"az": 0, **WIDE}, "shots": SHOTS, "loops": 6, "paced_frames": 180}


def make_server(d, cfg, out=None):
    st = {"error": None, "result": None, "done": threading.Event()}
    roots = {"/cache/": os.path.join(d, "warp_cache"), "/draco/": os.path.join(HERE, "..", "web_verify", "dist", "draco"), "/dist/": os.path.join(HERE, "dist")}
    fixed = {"/": os.path.join(HERE, "index.html"), "/physics1.glb": os.path.join(d, "rwt_glbs", "overfit_tee_physics1_rwt_springbone.glb"), "/body.glb": os.path.join(d, "work", "body_skinned.glb")}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body=b"", kind="text/plain"):
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/config.json":
                return self.reply(200, json.dumps(cfg).encode(), TYPES[".json"])
            f = fixed.get(p)
            for r, folder in roots.items():
                if p.startswith(r) and re.fullmatch(r"[\w.-]+", p[len(r):]):
                    f = os.path.join(folder, p[len(r):])
            if not f or not os.path.isfile(f):
                return self.reply(404)
            with open(f, "rb") as fh:
                self.reply(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

        def do_POST(self):
            body, m = self.rfile.read(int(self.headers.get("Content-Length", 0))), re.fullmatch(r"/(shot|dump)/([a-z0-9_]+)", self.path)
            if self.path == "/error":
                st["error"] = st["error"] or body.decode(errors="replace")
                st["done"].set()
            elif self.path == "/done":
                st["result"] = json.loads(body)
                st["done"].set()
            elif out and m:
                with open(os.path.join(out, m[2] + (".png" if m[1] == "shot" else ".bin")), "wb") as fh:
                    fh.write(body)
            self.reply(204)
    return http.server.ThreadingHTTPServer(("127.0.0.1", 0), H), st


def run(d, method, out, cfg, timeout=90):
    chrome = next((c for c in CHROME if c and os.path.exists(c)), None)
    if not chrome:
        raise SystemExit("no Chrome/Chromium found: set CHROME_BIN")
    os.makedirs(out, exist_ok=True)
    srv, st = make_server(d, cfg, out)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    prof = tempfile.mkdtemp(prefix="tee_chrome_")
    cmd = [chrome, "--headless=new", f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--use-mock-keychain",
           "--hide-scrollbars", "--enable-gpu", "--ignore-gpu-blocklist", *(["--use-angle=metal"] if sys.platform == "darwin" else []), "--force-color-profile=srgb", "--window-size={},{}".format(*cfg["size"]), f"http://127.0.0.1:{srv.server_port}/?capture=1&method={method}"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ok = st["done"].wait(timeout)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        srv.shutdown()
        shutil.rmtree(prof, ignore_errors=True)
    if st["error"] or not ok:
        raise SystemExit(f"{method}: {st['error'] or 'timeout'}")
    r = st["result"]
    if not r["is_webgl2"] or SOFTWARE.search(r["renderer"]):
        raise SystemExit(f"not a real GPU WebGL2 context: {r['renderer']}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["capture", "serve"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "serve":
        s, _ = make_server(a.dir, {**CONFIG, "body": True})
        print("\n".join(f"http://127.0.0.1:{s.server_port}/?method={m}" for m in METHODS), flush=True)
        return s.serve_forever()
    res = {}
    for body in (True, False):       # with the skinned body = the whole scene; without = what the garment itself costs
        for k in range(a.repeats):
            for m in METHODS[k % 3:] + METHODS[:k % 3]:
                cfg = {**CONFIG, "body": body, "shots": SHOTS if body and k == 0 else []}
                r = run(a.dir, m, os.path.join(a.dir, "work", "web", m) if body and k == 0 else tempfile.mkdtemp(prefix="tee_dump_"), cfg)
                res.setdefault(m, {}).setdefault("scene" if body else "garment_only", []).append(r)
                print(f"{m:15s} body={body} run {k + 1}: {r['ms_per_frame_sustained']:.3f} ms/frame, update {r['animation_update_ms_median']:.3f} ms, paced {r['paced']['interval_ms_median']:.2f} / p95 {r['paced']['interval_ms_p95']:.2f} ms", flush=True)
    out = {"note": "ms_per_frame_sustained: clip + spring solver or cache + render, 1-second loops of 60 frames, one GPU sync per loop, no vsync, 1200 x 1500 px, 2048 px soft shadow. Median of the loops of one run; reported value = median of the runs. paced = requestAnimationFrame at 60 Hz.", "methods": {}}
    for m, v in res.items():
        d = {}
        for s, runs in v.items():
            d[s] = {"ms_per_frame_runs": [round(r["ms_per_frame_sustained"], 3) for r in runs], "ms_per_frame_median_of_runs": round(statistics.median(r["ms_per_frame_sustained"] for r in runs), 3), "animation_update_ms_median": round(statistics.median(r["animation_update_ms_median"] for r in runs), 3),
                    "paced_interval_ms_median": round(statistics.median(r["paced"]["interval_ms_median"] for r in runs), 2), "paced_interval_ms_p95": round(statistics.median(r["paced"]["interval_ms_p95"] for r in runs), 2), "paced_over_20_ms_pct": round(statistics.median(r["paced"]["over_20_ms_pct"] for r in runs), 2), "draw_calls": runs[0]["draw_calls"], "triangles": runs[0]["triangles"], "load_ms": round(statistics.median(r["load_ms"] for r in runs), 1)}
        out["methods"][m] = {**d, **{k: v["scene"][0][k] for k in ("webgl_version", "renderer", "user_agent", "three_revision", "tee_bones", "spring_bones", "spring_solver", "tee_vertices", "tee_triangles", "cache_bytes", "material", "size_px", "spring_positions")}}
    with open(os.path.join(a.dir, "work", "web", "r3f_dynamic.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
