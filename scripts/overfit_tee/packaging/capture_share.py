#!/usr/bin/env python3
"""Open the finished share folder in real headless Chrome, use its page, take pictures and write the metrics. Standard library only.

  capture_share.py --share deliverables/overfit_tee_web_share --facts outputs/overfit_tee/standalone

Chrome gets no name resolution except 127.0.0.1, so a hidden CDN request fails visibly. Every request and console message is recorded.
"""
import argparse
import base64
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time

CHROME = os.environ.get("CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
SIZE, SCALE = 900, 2
M2, M1 = "overfit_tee_standalone.glb", "overfit_tee_standalone_mode1_ref.glb"
SHOTS = [("mode2_front", M2, "0deg 84deg auto", "auto", "Mode 2  front 0°"), ("mode2_left45", M2, "-45deg 84deg auto", "auto", "Mode 2  left 45°"), ("mode2_back", M2, "180deg 84deg auto", "auto", "Mode 2  back 180°"),
         ("mode2_lettering", M2, "0deg 90deg auto", "23deg", "Mode 2  lettering close-up"),
         ("mode2_interior_collar", M2, "0deg 35deg auto", "24deg", "Mode 2  interior: neckline from above"), ("mode2_interior_hem", M2, "28deg 138deg auto", "auto", "Mode 2  interior: hem and sleeves from below"),
         ("mode1_front", M1, "0deg 84deg auto", "auto", "Mode 1 reference  front 0°"), ("mode1_back", M1, "180deg 84deg auto", "auto", "Mode 1 reference  back 180°")]
READY = """new Promise((ok, no) => { const v = document.getElementById('viewer'); const t = setTimeout(() => no(new Error('model load timeout')), 40000);
  const go = () => { clearTimeout(t); ok(performance.now()); }; v.loaded ? go() : v.addEventListener('load', go, {once: true}); })"""
PIXELS = """(async () => { const v = document.getElementById('viewer'), b = await createImageBitmap(await v.toBlob({idealAspect: false}));
  const c = new OffscreenCanvas(b.width, b.height), x = c.getContext('2d'); x.drawImage(b, 0, 0); const d = x.getImageData(0, 0, b.width, b.height).data;
  let n = 0, white = 0, dark = 0; const h = new Uint32Array(256);
  for (let i = 0; i < d.length; i += 4) { if (d[i + 3] < 255) continue; n++; if (Math.min(d[i], d[i+1], d[i+2]) >= 250) white++;
    const l = Math.round(.2126 * d[i] + .7152 * d[i+1] + .0722 * d[i+2]); h[l]++; if (l < 80) dark++; }
  const q = (p) => { let s = 0; for (let k = 0; k < 256; k++) { s += h[k]; if (s >= p * n) return k; } };
  return {garment_px: n, clipped_white_pct: +(100 * white / n).toFixed(4), dark_px_pct: +(100 * dark / n).toFixed(4), luma_p5_p50_p95: [q(.05), q(.5), q(.95)]}; })()"""


class Chrome:
    """DevTools protocol over the two pipes of --remote-debugging-pipe."""

    def __init__(self):
        self.dir, (r, self.w), (self.r, w) = tempfile.mkdtemp(prefix="tee_share_"), os.pipe(), os.pipe()
        args = ["--headless=new", "--remote-debugging-pipe", f"--user-data-dir={self.dir}", "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--force-color-profile=srgb", "--hide-scrollbars", "--no-first-run",
                "--no-default-browser-check", "--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--use-mock-keychain",
                "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"]
        os.set_inheritable(r, True), os.set_inheritable(w, True)
        self.p = subprocess.Popen(["/bin/sh", "-c", f'exec "$0" "$@" 3<&{r} 4>&{w}', CHROME, *args], pass_fds=(r, w), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(r), os.close(w)
        self.id, self.cond, self.replies, self.events, self.session = 0, threading.Condition(), {}, [], None
        threading.Thread(target=self.read, daemon=True).start()
        t = next(x for x in self("Target.getTargets")["targetInfos"] if x["type"] == "page")
        self.session = self("Target.attachToTarget", targetId=t["targetId"], flatten=True)["sessionId"]
        for d in ("Page", "Runtime", "Network", "Log"):
            self(f"{d}.enable")
        self("Network.setCacheDisabled", cacheDisabled=True)

    def read(self):
        buf = b""
        while True:
            b = os.read(self.r, 1 << 20)
            if not b:
                return
            *msgs, buf = (buf + b).split(b"\0")
            with self.cond:
                for m in map(json.loads, msgs):
                    if "id" in m:
                        self.replies[m["id"]] = m
                    else:
                        self.events.append(m)
                self.cond.notify_all()

    def __call__(self, method, **params):
        self.id += 1
        i = self.id
        b = json.dumps({"id": i, "method": method, "params": params, **({"sessionId": self.session} if self.session else {})}).encode() + b"\0"
        while b:
            b = b[os.write(self.w, b):]
        with self.cond:
            if not self.cond.wait_for(lambda: i in self.replies, 60):
                raise SystemExit(f"Chrome did not answer {method}")
            m = self.replies.pop(i)
        if "error" in m:
            raise SystemExit(f"{method}: {m['error']}")
        return m["result"]

    def js(self, code):
        r = self("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise SystemExit(f"page error: {r['exceptionDetails'].get('exception', {}).get('description')}")
        return r["result"].get("value")

    def shot(self, path):
        with open(path, "wb") as f:
            f.write(base64.b64decode(self("Page.captureScreenshot", format="png")["data"]))

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        shutil.rmtree(self.dir, ignore_errors=True)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def serve(folder):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=folder))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}/"


def settle(c, frames=30):
    c.js(f"new Promise(ok => {{ let n = {frames}; const f = () => n-- ? requestAnimationFrame(f) : ok(); f(); }})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", required=True)
    ap.add_argument("--facts", required=True)
    a = ap.parse_args()
    shots = os.path.join(a.facts, "shots")
    os.makedirs(shots, exist_ok=True)
    server, url = serve(a.share)
    c, view = Chrome(), {}
    try:
        c("Emulation.setDeviceMetricsOverride", width=SIZE, height=SIZE, deviceScaleFactor=SCALE, mobile=False)
        nav = lambda: (c("Page.navigate", url=url + "index.html"), c.js("new Promise(ok => document.readyState === 'complete' ? ok() : addEventListener('load', () => ok()))"), c.js("customElements.whenDefined('model-viewer').then(() => 1)"), c.js(READY))[-1]
        first = [round(nav(), 1) for _ in range(3)]
        default = c.js("document.getElementById('viewer').getAttribute('src')")
        gl = c.js("(() => { const g = document.createElement('canvas').getContext('webgl2'), e = g.getExtension('WEBGL_debug_renderer_info'); return {webgl2: !!g, renderer: g.getParameter(e.UNMASKED_RENDERER_WEBGL)}; })()")
        # The controls themselves: rotation runs, stops, and reset returns after the camera was moved.
        turn = "document.getElementById('viewer').turntableRotation"
        time.sleep(2.2)
        t0 = c.js(turn); time.sleep(0.6); t1 = c.js(turn)
        c.js("document.getElementById('rotate').click()"); settle(c, 5)
        t2 = c.js(turn); time.sleep(0.6); t3 = c.js(turn)
        c.js("(() => { const v = document.getElementById('viewer'); v.cameraOrbit = '70deg 40deg auto'; v.jumpCameraToGoal(); })()"); settle(c)
        c.js("document.getElementById('reset').click()"); time.sleep(2.5)
        o = c.js("(() => { const o = document.getElementById('viewer').getCameraOrbit(); return [o.theta * 57.29578, o.phi * 57.29578]; })()")
        ui = {"auto_rotate_turns": t1 != t0, "auto_rotate_stops": t3 == t2, "reset_orbit_deg": [round(x, 2) for x in o], "reset_turntable_rad": c.js(turn)}
        loaded, switch = M2, None
        for name, glb, orbit, fov, _ in SHOTS:
            if glb != loaded:
                switch = round(c.js(f"""new Promise(ok => {{ const v = document.getElementById('viewer'), t = performance.now(); v.addEventListener('load', () => ok(performance.now() - t), {{once: true}});
                    document.querySelector('[data-src="./{glb}"]').click(); }})"""), 1)
                loaded = glb
                time.sleep(1.0)  # the loading bar fades out
            c.js(f"(() => {{ const v = document.getElementById('viewer'); v.resetTurntableRotation(0); v.fieldOfView = '{fov}'; v.cameraTarget = '0m {0.2 if 'collar' in name else 0}m 0m'; v.cameraOrbit = '{orbit}'; v.jumpCameraToGoal(); }})()")
            settle(c)
            c.shot(os.path.join(shots, name + ".png"))
            view[name] = {"camera_orbit": orbit, "src": c.js("document.getElementById('viewer').getAttribute('src')"), **c.js(PIXELS)}
        dims = c.js("(() => { const v = document.getElementById('viewer'), d = v.getDimensions(), b = v.getBoundingBoxCenter(); return {size_m: [d.x, d.y, d.z], center_m: [b.x, b.y, b.z]}; })()")
        time.sleep(0.5)
        ev = list(c.events)
        log = [f"{e['params']['type']}: " + " ".join(str(x.get("value", x.get("description", ""))) for x in e["params"]["args"]) for e in ev if e["method"] == "Runtime.consoleAPICalled"]
        bad = [x for x in log if x.split(":")[0] in ("error", "assert")] + [e["params"]["exceptionDetails"]["text"] for e in ev if e["method"] == "Runtime.exceptionThrown"] + \
              [e["params"]["entry"]["text"] for e in ev if e["method"] == "Log.entryAdded" and e["params"]["entry"]["level"] == "error"]
        req = sorted({e["params"]["request"]["url"] for e in ev if e["method"] == "Network.requestWillBeSent"})
        http_bad = [(e["params"]["response"]["url"], e["params"]["response"]["status"]) for e in ev if e["method"] == "Network.responseReceived" and e["params"]["response"]["status"] >= 400]
        failed = [e["params"].get("errorText") for e in ev if e["method"] == "Network.loadingFailed" and not e["params"].get("canceled")]
        external = [u for u in req if not u.startswith((url, "data:", "blob:"))]
        version = c("Browser.getVersion")["product"]
        load = lambda *p: json.load(open(os.path.join(a.facts, *p)))
        models = {}
        for m, f in (("mode2", M2), ("mode1", M1)):
            facts, build = load(f"{m}.facts.json"), load(f"{m}.build.json")
            with open(os.path.join(a.share, f), "rb") as fh:
                b = fh.read()
            if len(b) != facts["bytes"]:
                raise SystemExit(f"{f} is not the file that was checked")
            models[f] = {"source": f"Track C {m}, static XPBD settled mesh", "sha256": hashlib.sha256(b).hexdigest(), **facts, "exterior_cotton_L": build["exterior_cotton_L"], "interior_cotton_L": build["interior_cotton_L"],
                         "interior_darker_pct": build["interior_darker_pct"], "interior_occlusion_p5_p50_p95": build["interior_occlusion_p5_p50_p95"], "inside_poking_through": build["inside_poking_through"], "back_panel_dark_ink_pct": build["back_panel_dark_ink_pct"],
                         "rendered_clipped_white_pct": max(v["clipped_white_pct"] for v in view.values() if v["src"].endswith("/" + f)), "rendered_back_dark_px_pct": view[f"{m}_back"]["dark_px_pct"]}
        models[M1]["mode1_back_dark_ink_bleed_pct"] = models[M1]["back_panel_dark_ink_pct"]
        r = {"note": "Measurements only, no verdict.", "created_at": time.strftime("%Y-%m-%d %H:%M:%S%z"), "models": models, "default_model": default,
             "page": {"browser": version, **gl, "viewport_css_px": SIZE, "device_scale_factor": SCALE, "page_to_model_visible_ms_3_runs": first, "page_to_model_visible_ms_median": statistics.median(first), "switch_to_mode1_ms": switch,
                      "load_note": "local server on this Mac, cache disabled", "js_or_webgl_errors": bad, "console_messages": sorted(set(log)), "http_errors": http_bad, "failed_requests": failed, "external_requests": external,
                      "requests": [re.sub(r"^http://127\.0\.0\.1:\d+/", "./", u)[:90] for u in req if not u.startswith("blob:")], "controls": ui, "model_viewer_bounding_box_mode1": dims}, "views": view}
        with open(os.path.join(a.share, "standalone_metrics.json"), "w") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
        sheet(c, shots, r, os.path.join(a.share, "standalone_web_preview_sheet.png"))
    finally:
        c.close()
        server.shutdown()
    print(json.dumps({k: v for k, v in r["page"].items()}, indent=1), json.dumps(view))


def sheet(c, shots, r, out):
    m = r["models"]
    line = lambda f, t: (f"{t}: {m[f]['size_mb']} MB, Draco {m[f]['draco_primitives']}, {m[f]['triangles']:,} triangles, albedo max {m[f]['albedo_white_srgb_max']}, clipped white {m[f]['rendered_clipped_white_pct']} %, "
                         f"inside L* {m[f]['interior_cotton_L']} (outside {m[f]['exterior_cotton_L']}), box centre {max(abs(x) for x in m[f]['bbox_center_m']) * 1000:.3f} mm from origin")
    cells = "".join(f"<figure><figcaption>{t}</figcaption><img src='{n}.png'></figure>" for n, _, _, _, t in SHOTS)
    page = f"""<!doctype html><meta charset=utf-8><style>body{{margin:0;padding:24px;background:#1c1c1e;color:#eee;font:16px system-ui;width:2552px;box-sizing:border-box}}h1{{font-size:26px;margin:0 0 8px}}p{{margin:4px 0}}
main{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:16px}}figure{{margin:0}}img{{width:100%;display:block}}figcaption{{padding:6px 0;font-size:18px}}</style>
<h1>Standalone overfit tee in index.html (model-viewer, no avatar)</h1><p>{line(M2, 'Default, Mode 2')}</p><p>{line(M1, 'Reference, Mode 1')}</p>
<p>{r['page']['browser']}, {r['page']['renderer']}; model visible after {r['page']['page_to_model_visible_ms_median']:.0f} ms (local server); errors {len(r['page']['js_or_webgl_errors'])}, external requests {len(r['page']['external_requests'])}. Measurements only, no verdict.</p><main>{cells}</main>"""
    with open(os.path.join(shots, "sheet.html"), "w") as f:
        f.write(page)
    s, url = serve(shots)
    c("Emulation.setDeviceMetricsOverride", width=2552, height=1550, deviceScaleFactor=1, mobile=False)
    c("Page.navigate", url=url + "sheet.html")
    time.sleep(0.5)
    c.js("Promise.all([...document.images].map(i => i.decode()))")
    h = c.js("Math.ceil(document.body.getBoundingClientRect().height)")
    c("Emulation.setDeviceMetricsOverride", width=2552, height=h, deviceScaleFactor=1, mobile=False)
    c.shot(out)
    s.shutdown()


if __name__ == "__main__":
    main()
