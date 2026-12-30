#!/usr/bin/env python3
"""Render a garment GLB with the R3F viewer in real headless Chrome (WebGL2 on the GPU). Standard library only.

  serve_and_capture.py capture --garment web.glb --out <dir> [--mannequin body.glb | --standalone]
  serve_and_capture.py serve   --garment web.glb [--mannequin body.glb]        look at it in a normal browser

The page itself reads its canvas back and POSTs PNGs, timings and renderer details to this server (127.0.0.1 only).
A software renderer is reported as such and makes capture fail unless --allow-software is given.
"""
import argparse
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = [os.environ.get("CHROME_BIN", ""), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome") or "", shutil.which("chromium") or ""]
TYPES = {".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".json": "application/json"}
# Same camera convention as the Cycles views (0 = front, + = toward subject-left), glTF axes: x, y up, z front.
UPPER = {"target": [0, 1.13, 0.01], "span": 1.26}
VIEWS = [{"name": "r3f_front", "az": 0, **UPPER}, {"name": "r3f_left45", "az": -45, **UPPER}, {"name": "r3f_back", "az": 180, **UPPER}]
LOOK = {"exposure": 0.95, "background": "#999999", "env_intensity": 0.42, "key_intensity": 1.9, "back_intensity": 1.3, "key_az_el_deg": [38, 38]}
SOFTWARE = re.compile(r"swiftshader|llvmpipe|software|basic render", re.I)


def make_server(garment, mannequin, config, out=None):
    state = {"shots": [], "error": None, "result": None, "done": threading.Event()}
    static = {"/garment.glb": garment, "/mannequin.glb": mannequin}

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


def capture(garment, out, mannequin=None, look=None, views=None, size=(1200, 1500), timed_frames=120, timeout=90, allow_software=False):
    chrome = next((c for c in CHROME if c and os.path.exists(c)), None)
    if not chrome:
        raise SystemExit("no Chrome/Chromium found: set CHROME_BIN")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):  # a stale picture must not survive a failed run
        if f.endswith(".png"):
            os.remove(os.path.join(out, f))
    config = {**LOOK, **(look or {}), "fov": 40, "views": views or VIEWS, "size": list(size), "timed_frames": timed_frames, "mannequin": bool(mannequin)}
    server, state = make_server(garment, mannequin, config, out)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp(prefix="tee_chrome_")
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
    r = state["result"]
    r["software_renderer"] = bool(SOFTWARE.search(r["renderer"]))
    r["config"], r["shots"], r["glb_size_mb"] = config, sorted(state["shots"]), round(os.path.getsize(garment) / 1e6, 3)
    r["r3f_ms_per_frame"] = round(max(v["ms_per_frame_sustained"] for v in r["views"].values()), 3)
    r["timing_note"] = "slowest view, sustained: 4 batches of 60 frames, each closed by one blocking readback, median; local machine GPU, no vsync; varies several-fold between runs, repeat before comparing"
    if not r["is_webgl2"] or (r["software_renderer"] and not allow_software):
        raise SystemExit(f"not a real GPU WebGL2 context: {r['renderer']}")
    with open(os.path.join(out, "web_capture.json"), "w") as f:
        json.dump(r, f, indent=1)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["capture", "serve"])
    ap.add_argument("--garment", required=True)
    ap.add_argument("--mannequin")
    ap.add_argument("--standalone", action="store_true", help="garment only")
    ap.add_argument("--out")
    ap.add_argument("--look", help="JSON overriding exposure, env_intensity, key_intensity, ...")
    ap.add_argument("--allow-software", action="store_true")
    a = ap.parse_args()
    look = json.loads(a.look) if a.look else {}
    body = None if a.standalone else a.mannequin
    if a.mode == "capture":
        if not a.out:
            ap.error("capture needs --out")
        r = capture(a.garment, a.out, body, look, allow_software=a.allow_software)
        print(json.dumps({k: r[k] for k in ("renderer", "webgl_version", "r3f_ms_per_frame", "garment_triangles", "glb_size_mb", "shots")}, indent=1))
        return
    s, _ = make_server(a.garment, body, {**LOOK, **look, "fov": 40, "views": VIEWS, "size": [1200, 1500], "timed_frames": 0, "mannequin": bool(body)})
    print(f"http://127.0.0.1:{s.server_port}/viewer_r3f.html")
    s.serve_forever()


if __name__ == "__main__":
    main()
