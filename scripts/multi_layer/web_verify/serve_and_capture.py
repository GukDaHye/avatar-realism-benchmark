#!/usr/bin/env python3
"""Render separate garment layer GLBs with the R3F viewer in real headless Chrome (WebGL2 on the GPU). Standard library only.

  serve_and_capture.py capture --top t.glb [--bottom b.glb] [--jacket j.glb] [--occlusion-json m.json] --out <dir> [--mannequin body.glb]
  serve_and_capture.py serve   (same inputs, no --out)        look at it in a normal browser, with layer and mask switches

The page reads its canvas back and POSTs PNGs, timings and renderer details to this server (127.0.0.1 only). Chrome is started
three times: frame times of one file differ between runs, so the median of three is reported and all three are kept.
A software renderer is reported as such and makes capture fail unless --allow-software is given.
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
CHROME = [os.environ.get("CHROME_BIN", ""), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome") or "", shutil.which("chromium") or ""]
TYPES = {".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".json": "application/json"}
# Same camera convention as the Cycles views (0 = front, + = toward subject-left), glTF axes: x, y up, z front.
FULL = {"target": [0, 0.80, 0], "span": 1.88}
VIEWS = [{"name": "r3f_front", "az": 0, **FULL}, {"name": "r3f_left45", "az": -45, **FULL}, {"name": "r3f_back", "az": 180, **FULL},
         {"name": "r3f_waistline", "az": 22, "el": 4, "target": [0.02, 0.96, 0.03], "span": 0.62}]
LAYERS = ("top", "bottom", "jacket")
LOOK = {"exposure": 0.95, "background": "#999999", "env_intensity": 0.42, "key_intensity": 1.9, "back_intensity": 1.3, "key_az_el_deg": [38, 38]}
SOFTWARE = re.compile(r"swiftshader|llvmpipe|software|basic render", re.I)


def make_server(layers, mannequin, config, out=None):
    state = {"shots": [], "error": None, "result": None, "done": threading.Event()}
    static = {**{f"/layer/{k}.glb": p for k, p in layers.items()}, **({"/mannequin.glb": mannequin} if mannequin else {})}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body=b"", kind="text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/config.json":
                return self.reply(200, json.dumps(config).encode(), TYPES[".json"])
            f = static.get(p) or os.path.realpath(os.path.join(HERE, p.lstrip("/")))
            if p not in static and not f.startswith(os.path.realpath(HERE) + os.sep) or not os.path.isfile(f):
                return self.reply(404)
            with open(f, "rb") as fh:
                self.reply(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/error":
                state["error"] = state["error"] or body.decode(errors="replace")
                state["done"].set()
            elif self.path == "/done":
                state["result"] = json.loads(body)
                state["done"].set()
            elif out and re.fullmatch(r"/shot/[a-z0-9_]+", self.path) and body[:4] == b"\x89PNG":
                name = self.path[6:] + ".png"
                with open(os.path.join(out, name), "wb") as fh:
                    fh.write(body)
                state["shots"].append(name)
            self.reply(204)
    return http.server.ThreadingHTTPServer(("127.0.0.1", 0), H), state


def configuration(layers, mannequin, occlusion, look=None, size=(1200, 1600), shots=True):
    return {**LOOK, **(look or {}), "fov": 40, "views": VIEWS, "size": list(size), "layers": [k for k in LAYERS if k in layers], "mannequin": bool(mannequin),
            "occlusion": json.load(open(occlusion)) if occlusion else None, "shots": shots}


def one_run(chrome, layers, mannequin, config, out, timeout):
    size = config["size"]
    server, state = make_server(layers, mannequin, config, out)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp(prefix="ml_chrome_")
    angle = ["--use-angle=metal"] if sys.platform == "darwin" else []
    cmd = [chrome, "--headless=new", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
           "--disable-background-networking", "--disable-component-update", "--disable-sync", "--use-mock-keychain", "--hide-scrollbars",
           "--enable-gpu", "--ignore-gpu-blocklist", *angle, "--force-color-profile=srgb", f"--window-size={size[0]},{size[1]}",
           f"http://127.0.0.1:{server.server_port}/viewer_r3f.html?capture=1"]
    with open(os.path.join(profile, "chrome.log"), "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        finished = state["done"].wait(timeout)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        server.shutdown()
        with open(os.path.join(profile, "chrome.log")) as f:
            tail = f.read()[-1500:]
        shutil.rmtree(profile, ignore_errors=True)
    if state["error"] or not finished:
        raise SystemExit(f"web capture failed: {state['error'] or 'timeout'}\n{tail}")
    return {**state["result"], "shots": sorted(state["shots"])}


def capture(layers, out, mannequin=None, occlusion=None, look=None, repeats=3, timeout=90, allow_software=False):
    chrome = next((c for c in CHROME if c and os.path.exists(c)), None)
    if not chrome:
        raise SystemExit("no Chrome/Chromium found: set CHROME_BIN")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):  # a stale picture must not survive a failed run
        if f.endswith(".png"):
            os.remove(os.path.join(out, f))
    runs = [one_run(chrome, layers, mannequin, configuration(layers, mannequin, occlusion, look, shots=i == 0), out, timeout) for i in range(repeats)]
    r = runs[0]
    r["software_renderer"] = bool(SOFTWARE.search(r["renderer"]))
    r["config"] = {k: v for k, v in configuration(layers, mannequin, None, look).items() if k != "occlusion"}
    r["glb_size_mb"] = {k: round(os.path.getsize(p) / 1e6, 3) for k, p in layers.items()}
    per_run = [round(max(v["ms_per_frame"] for v in x["views"].values()), 3) for x in runs]
    med = lambda key: {k: round(statistics.median(x[key][k] for x in runs), 2) for k in r[key]}
    r["r3f_ms_per_frame"], r["runs_ms_per_frame"] = statistics.median(per_run), per_run
    r["view_ms_per_frame"] = {n: round(statistics.median(x["views"][n]["ms_per_frame"] for x in runs), 3) for n in r["views"]}
    r["toggle_ms"], r["swap_ms"] = med("toggle_ms"), med("swap_ms")
    r["layer_toggle_ms"], r["layer_swap_ms"] = max(r["toggle_ms"].values()), max(r["swap_ms"].values())
    r["draw_calls"], r["triangles_drawn"] = (max(v[k] for v in r["views"].values()) for k in ("draw_calls", "triangles"))
    r["timing_note"] = ("frame: slowest view of each run (4 batches of 60 frames, each closed by a GPU sync, no vsync), median of the runs; toggle and swap: slowest layer, until the GPU finished the new picture, "
                        "files served from this machine; triangles_drawn and draw_calls include the shadow pass")
    if not r["is_webgl2"] or (r["software_renderer"] and not allow_software):
        raise SystemExit(f"not a real GPU WebGL2 context: {r['renderer']}")
    with open(os.path.join(out, "web_capture.json"), "w") as f:
        json.dump(r, f, indent=1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["capture", "serve"])
    for k in LAYERS:
        ap.add_argument(f"--{k}")
    ap.add_argument("--occlusion-json")
    ap.add_argument("--mannequin")
    ap.add_argument("--out")
    ap.add_argument("--look", help="JSON overriding exposure, env_intensity, key_intensity, ...")
    ap.add_argument("--allow-software", action="store_true")
    a = ap.parse_args()
    look = json.loads(a.look) if a.look else {}
    layers = {k: getattr(a, k) for k in LAYERS if getattr(a, k)}
    if not layers or (a.mode == "capture" and not a.out):
        ap.error("at least one layer is required, and capture needs --out")
    if a.mode == "capture":
        r = capture(layers, a.out, a.mannequin, a.occlusion_json, look, allow_software=a.allow_software)
        print(json.dumps({k: r[k] for k in ("renderer", "r3f_ms_per_frame", "runs_ms_per_frame", "view_ms_per_frame", "toggle_ms", "swap_ms", "masked_triangles", "draw_calls", "triangles_drawn", "load_ms", "shots")}, indent=1))
        return
    s, _ = make_server(layers, a.mannequin, configuration(layers, a.mannequin, a.occlusion_json, look))
    print(f"http://127.0.0.1:{s.server_port}/viewer_r3f.html", flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main()
