#!/usr/bin/env python3
"""Open the finished page in real headless Chrome with every outside host blocked, press its buttons, time it and take pictures. Mac, standard library only.
  capture.py [--repeats 3]     -> deliverables/track_c_web_share/package_metrics.json, outputs/track_c_compare/shots/*.png"""
import argparse
import base64
import functools
import http.server
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "scripts", "multi_layer", p) for p in ("packaging", "web_verify")]
from capture_package import Tab  # noqa: E402
from serve_and_capture import CHROME, SOFTWARE  # noqa: E402
from check_baseline import check  # noqa: E402

DIR, OUT = os.path.join(ROOT, "deliverables", "track_c_web_share"), os.path.join(ROOT, "outputs", "track_c_compare")
MODELS = ["track_c_tee_standalone.glb", "track_a_tee_standalone_baseline.glb", "track_c_3layer_standalone.glb"]
SIZE = 900
# One camera per view for both tees; the outfit is taller, so it has its own distance and close-up target.
VIEWS = {"front": ("0deg 84deg {d}", "0m 0m 0m"), "left45": ("-45deg 84deg {d}", "0m 0m 0m"), "back": ("180deg 84deg {d}", "0m 0m 0m"), "lettering": ("0deg 88deg {c}", "0m {y}m 0m")}
CAM = [dict(d="1.75m", c="1.05m", y=0), dict(d="1.75m", c="1.05m", y=0), dict(d="3.2m", c="1.15m", y=0.42)]
HOOK = """document.addEventListener('load',e=>{if(e.target.tagName==='MODEL-VIEWER')requestAnimationFrame(()=>requestAnimationFrame(()=>{(window.__loads??=[]).push(performance.now())}))},true);
addEventListener('click',e=>{if(e.target.dataset?.src)window.__click=performance.now()},true);"""


class Files(http.server.SimpleHTTPRequestHandler):       # like python3 -m http.server: browser cache allowed
    served = []

    def log_message(self, *_):
        pass

    def log_request(self, code="-", size="-"):
        Files.served.append((self.path, int(code)))


def button(i):
    return f"document.querySelectorAll('[data-src]')[{i}]"


def press(t, expr):
    x, y, top = t.js(f"(()=>{{const e={expr},r=e.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return [x,y,document.elementFromPoint(x,y)===e]}})()")
    assert top, expr + " is covered"
    for k in ("mousePressed", "mouseReleased"):
        t.call("Input.dispatchMouseEvent", type=k, x=x, y=y, button="left", clickCount=1)


def switch(t, i):
    n = t.js("__loads.length")
    press(t, button(i))
    t.until(f"__loads.length>{n} && {button(i)}.getAttribute('aria-pressed')==='true'")
    return t.js("__loads.at(-1)-__click")


def shot(t, name):
    with open(os.path.join(OUT, "shots", name + ".png"), "wb") as f:
        f.write(base64.b64decode(t.call("Page.captureScreenshot", format="png")["data"]))


def look(t, orbit, target):
    t.call("Input.dispatchMouseEvent", type="mouseMoved", x=SIZE - 20, y=SIZE - 20)      # no button stays highlighted
    t.js(f"(async()=>{{const v=document.getElementById('viewer');v.resetTurntableRotation(0);v.cameraTarget='{target}';v.cameraOrbit='{orbit}';v.fieldOfView='30deg';await v.updateComplete;v.jumpCameraToGoal();for(let i=0;i<4;i++)await new Promise(requestAnimationFrame)}})()")


def session(chrome, url, first):
    prof = tempfile.mkdtemp(prefix="trackc_")
    p = subprocess.Popen([chrome, "--headless=new", "--use-angle=metal", "--remote-debugging-port=0", f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update",
                          "--disable-sync", "--mute-audio", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        f, end = os.path.join(prof, "DevToolsActivePort"), time.time() + 30
        while not (os.path.exists(f) and open(f).read().count("\n")):
            if time.time() > end:
                raise TimeoutError("Chrome did not start")
            time.sleep(0.05)
        port = open(f).read().split()[0]
        t = Tab(next(x for x in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if x["type"] == "page")["webSocketDebuggerUrl"])
        for d in ("Page", "Runtime", "Network", "Log"):
            t.call(d + ".enable")
        t.call("Emulation.setDeviceMetricsOverride", width=SIZE, height=SIZE, deviceScaleFactor=2, mobile=False)
        t.call("Page.addScriptToEvaluateOnNewDocument", source=HOOK)
        t.call("Page.navigate", url=url)
        t.until("window.__loads?.length>0")
        r = {"first_model_ms": t.js("__loads[0]"), "default_model": t.js("document.getElementById('viewer').getAttribute('src')")}
        r["webgl"] = t.js("(()=>{const x=document.createElement('canvas').getContext('webgl2'),d=x.getExtension('WEBGL_debug_renderer_info');return {webgl2:!!x,renderer:x.getParameter(d.UNMASKED_RENDERER_WEBGL),user_agent:navigator.userAgent}})()")
        a = t.js("document.getElementById('viewer').turntableRotation")
        time.sleep(1.8)
        r["auto_rotate_turns"] = t.js("document.getElementById('viewer').turntableRotation") != a
        press(t, "document.getElementById('rotate')")
        r["auto_rotate_stops"] = t.js("!document.getElementById('viewer').hasAttribute('auto-rotate')")
        t.until("performance.getEntriesByType('resource').filter(e=>e.name.endsWith('.glb')&&e.responseEnd>0).length>=3")
        r["switch_first_ms"] = {MODELS[i]: switch(t, i) for i in (1, 2)}
        r["switch_again_ms"] = {m: [] for m in MODELS}
        for _ in range(4):
            for i in range(3):
                r["switch_again_ms"][MODELS[i]].append(switch(t, i))
        look(t, "77deg 40deg 2m", "0m 0.1m 0m")
        switch(t, 0)
        press(t, "document.getElementById('reset')")
        time.sleep(1.5)
        o = t.js("(()=>{const v=document.getElementById('viewer'),o=v.getCameraOrbit(),c=v.getCameraTarget();return [o.theta,o.phi,o.radius,c.x,c.y,c.z]})()")
        r["reset_view_orbit"] = o
        r["reset_view_ok"] = all(abs(x - y) < 0.01 for x, y in zip(o, (0, 84 * 3.14159265 / 180, 1.75, 0, 0, 0)))
        if first:
            r["orbits"], r["clipped"] = {}, {}
            for i, m in enumerate(MODELS):
                if not t.js(button(i) + ".getAttribute('aria-pressed')==='true'"):
                    switch(t, i)
                time.sleep(1.6)                         # the loading bar fades out 1.3 s after a switch
                for v, (orbit, target) in VIEWS.items():
                    look(t, orbit.format(**CAM[i]), target.format(**CAM[i]))
                    shot(t, f"{i}_{v}")
                    r["orbits"][f"{m}:{v}"] = t.js("(()=>{const v=document.getElementById('viewer'),o=v.getCameraOrbit();return [+(o.theta*180/Math.PI).toFixed(2),+(o.phi*180/Math.PI).toFixed(2),+o.radius.toFixed(4),+v.getFieldOfView().toFixed(2)]})()")
                    # The canvas alone has a transparent background, so solid pixels are the garment: no buttons, no backdrop, no shadow.
                    r["clipped"][f"{m}:{v}"] = t.js("""(async()=>{const b=await createImageBitmap(await document.getElementById('viewer').toBlob({mimeType:'image/png'})),c=new OffscreenCanvas(b.width,b.height).getContext('2d',{willReadFrequently:true});c.drawImage(b,0,0);
                      const d=c.getImageData(0,0,b.width,b.height).data;let n=0,w=0,hi=0;for(let i=0;i<d.length;i+=4)if(d[i+3]===255){n++;const m=Math.min(d[i],d[i+1],d[i+2]);if(m>=250)w++;if(m>hi)hi=m}return {garment_px:n,canvas_px:d.length/4,clipped_white_pct:100*w/n,brightest_min_channel:hi}})()""")
            t.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=2, mobile=True)
            switch(t, 0)
            press(t, "document.getElementById('reset')")
            time.sleep(1.5)
            shot(t, "phone")
            switch(t, 2)
            time.sleep(1.6)
            shot(t, "phone_outfit")
            r["phone_page_overflows"] = t.js("document.documentElement.scrollWidth>innerWidth")
        E = t.events
        r["requests"] = [e["params"]["request"]["url"] for e in E if e["method"] == "Network.requestWillBeSent"]
        r["failed"] = [e["params"].get("errorText") for e in E if e["method"] == "Network.loadingFailed"]
        r["console"] = [f"{e['params']['type']}: " + " ".join(str(v.get("value", v.get("description"))) for v in e["params"]["args"]) for e in E if e["method"] == "Runtime.consoleAPICalled"]
        r["console"] += [f"error: {json.dumps(e['params'])[:400]}" for e in E if e["method"] == "Runtime.exceptionThrown"]
        r["console"] += [f"{e['params']['entry']['level']}: {e['params']['entry']['text']}" for e in E if e["method"] == "Log.entryAdded"]
        r["error_box_shown"] = t.js("!document.getElementById('error').hidden")
        k = len(t.events)                               # known answer, after everything was recorded: outside hosts are blocked and the recorder would see a request
        r["control_blocked"] = t.js("fetch('https://example.com/').then(()=>false,()=>true)")
        r["control_seen"] = any(e["method"] == "Network.requestWillBeSent" and "example.com" in e["params"]["request"]["url"] for e in t.events[k:])
        return r
    finally:
        p.terminate()
        p.wait(20)
        shutil.rmtree(prof, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    shutil.rmtree(os.path.join(OUT, "shots"), ignore_errors=True)
    os.makedirs(os.path.join(OUT, "shots"))
    chrome = next(c for c in CHROME if c and os.path.exists(c))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Files, directory=DIR))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/"
    runs = [session(chrome, url, i == 0) for i in range(a.repeats)]
    srv.shutdown()
    r, facts, move = runs[0], json.load(open(os.path.join(OUT, "facts.json"))), json.load(open(os.path.join(OUT, "center.json")))
    outside = [u for x in runs for u in x["requests"] if not u.startswith((url, "blob:" + url, "data:"))]
    st = lambda v: {"median": round(statistics.median(v), 1), "max": round(max(v), 1), "n": len(v)}
    albedo = {MODELS[0]: ("deliverables/overfit_tee_web_share/standalone_metrics.json", lambda d: d["models"]["overfit_tee_standalone.glb"]["albedo_white_srgb_max"]), MODELS[1]: ("outputs/overfit_tee/track_a/mode2/metrics.json", lambda d: d["albedo_white_srgb_max"]),
              MODELS[2]: ("deliverables/multi_layer_web_share/package_metrics.json", lambda d: d["files"]["outfit_3layer_combined.glb"]["base_color_srgb_max"]["ml_top_base"])}
    origin = {MODELS[0]: "byte copy of deliverables/overfit_tee_web_share/overfit_tee_standalone.glb", MODELS[1]: "outputs/overfit_tee/track_a/final_glbs/track_a_mode2.glb, positions translated, Draco encoded again", MODELS[2]: "byte copy of deliverables/multi_layer_web_share/outfit_3layer_combined.glb"}
    models = {}
    for m in MODELS:
        assert os.path.getsize(os.path.join(DIR, m)) == facts[m]["size_bytes"], m
        src, get = albedo[m]
        models[m] = {"source": origin[m], **facts[m], "albedo_white_srgb_max": get(json.load(open(os.path.join(ROOT, src)))), "albedo_read_from": src,
                     "rendered_clipped_white_pct": {v: round(r["clipped"][f"{m}:{v}"]["clipped_white_pct"], 4) for v in VIEWS}, "brightest_min_channel_0_255": max(r["clipped"][f"{m}:{v}"]["brightest_min_channel"] for v in VIEWS)}
    models[MODELS[1]]["recentring"] = move
    logs = sorted({s for x in runs for s in x["console"]})
    out = {"note": "Measurements only, no verdict.", "created_at": time.strftime("%F %T%z"), "models": models, "default_model": r["default_model"], "track_a_baseline_files": check(),
           "page": {**r["webgl"], "software_renderer": bool(SOFTWARE.search(r["webgl"]["renderer"])), "fresh_browsers": a.repeats, "viewport_css_px": SIZE, "device_scale_factor": 2, "chrome_flags": "--headless=new --use-angle=metal --host-resolver-rules='MAP * ~NOTFOUND , EXCLUDE 127.0.0.1'",
                    "timing_note": "local server; first model: from navigation start; switch: from the click until two frames after the load event, files already fetched by the page in the background", "first_model_ms": st([x["first_model_ms"] for x in runs]),
                    "switch_first_ms": {m: st([x["switch_first_ms"][m] for x in runs]) for m in MODELS[1:]}, "switch_again_ms": {m: st([v for x in runs for v in x["switch_again_ms"][m]]) for m in MODELS},
                    "auto_rotate_turns": all(x["auto_rotate_turns"] for x in runs), "auto_rotate_stops": all(x["auto_rotate_stops"] for x in runs), "reset_view_ok": all(x["reset_view_ok"] for x in runs), "phone_390px_overflows": r["phone_page_overflows"]},
           "cameras_theta_phi_radius_fov": r["orbits"], "external_requests": len(outside), "external_urls": outside, "control_outside_host_blocked": all(x["control_blocked"] for x in runs), "control_request_seen_by_recorder": all(x["control_seen"] for x in runs),
           "http_errors": [s for s in Files.served if s[1] >= 400], "failed_requests": [f for x in runs for f in x["failed"]], "console_errors": sum(s.startswith(("error", "assert")) for x in runs for s in x["console"]), "console_messages": logs, "error_box_shown": any(x["error_box_shown"] for x in runs), "local_files_requested": sorted({p for p, _ in Files.served})}
    json.dump(out, open(os.path.join(DIR, "package_metrics.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))
    for m in MODELS:
        print(m, models[m]["rendered_clipped_white_pct"], models[m]["brightest_min_channel_0_255"], models[m]["albedo_white_srgb_max"])


if __name__ == "__main__":
    main()
