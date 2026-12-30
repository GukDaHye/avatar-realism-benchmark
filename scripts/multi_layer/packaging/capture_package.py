#!/usr/bin/env python3
"""Open the finished package in real headless Chrome with every outside host blocked, press its real buttons, measure and take pictures. Mac, standard library only.

  capture_package.py [--dir deliverables/multi_layer_web_share] [--repeats 3]    -> <dir>/package_metrics.json, outputs/multi_layer/packaging/shots/*.png

The page is served by a plain http.server and is not changed for the test. Chrome is driven through its DevTools protocol.
"""
import argparse
import base64
import functools
import hashlib
import http.server
import json
import os
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "multi_layer", "web_verify"))
from serve_and_capture import CHROME, SOFTWARE  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "multi_layer", "packaging")
SIZE = (1000, 1300)


class Quiet(http.server.SimpleHTTPRequestHandler):
    served = []

    def log_message(self, *_):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_request(self, code="-", size="-"):
        Quiet.served.append((self.path, int(code)))


class Tab:
    """Minimal WebSocket client for one DevTools target."""
    def __init__(self, url):
        host, path = url[5:].split("/", 1)
        self.s, self.n, self.events, self.buf = socket.create_connection((host.split(":")[0], int(host.split(":")[1])), 60), 0, [], b""
        self.s.sendall(f"GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        while b"\r\n\r\n" not in self.buf:
            self.buf += self.s.recv(4096)
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        assert b" 101 " in head.split(b"\r\n")[0], head

    def take(self, n):
        while len(self.buf) < n:
            b = self.s.recv(1 << 20)
            if not b:
                raise ConnectionError("Chrome closed the connection")
            self.buf += b
        r, self.buf = self.buf[:n], self.buf[n:]
        return r

    def message(self):
        data = b""
        while True:
            a, b = self.take(2)
            n = b & 127
            n = struct.unpack(">H", self.take(2))[0] if n == 126 else struct.unpack(">Q", self.take(8))[0] if n == 127 else n
            part = self.take(n)
            if a & 15 in (0, 1, 2):
                data += part
                if a & 128:
                    return json.loads(data)

    def call(self, method, **params):
        self.n += 1
        body, key = json.dumps({"id": self.n, "method": method, "params": params}).encode(), os.urandom(4)
        n = len(body)
        self.s.sendall(b"\x81" + (bytes([128 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n)) + key + bytes(c ^ key[i & 3] for i, c in enumerate(body)))
        while True:
            m = self.message()
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]
            self.events.append(m)

    def js(self, code):
        r = self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:600])
        return r["result"].get("value")

    def until(self, code, seconds=60):
        end = time.time() + seconds
        while not self.js(code):
            if time.time() > end:
                raise TimeoutError(code)
            time.sleep(0.02)

    def click(self, ident):
        self.until(f"!document.getElementById('{ident}').disabled")
        x, y, top = self.js(f"(()=>{{const e=document.getElementById('{ident}'),r=e.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return [x,y,document.elementFromPoint(x,y)===e]}})()")
        assert top, f"{ident} is covered by something else"
        for t in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)
        self.until(f"document.getElementById('{ident}').getAttribute('aria-pressed')==='true' && !document.getElementById('{ident}').disabled")

    def picture(self, name, frame=None, look=(0, 0)):
        if frame is not None:
            self.js(f"preview.seek({frame})")
        self.js(f"preview.look({','.join(map(str, look))}); new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(ok))))")
        data = base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])
        with open(os.path.join(OUT, "shots", name + ".png"), "wb") as f:
            f.write(data)


def session(chrome, url, first):
    prof = tempfile.mkdtemp(prefix="ml_pack_")
    p = subprocess.Popen([chrome, "--headless=new", "--use-angle=metal", "--remote-debugging-port=0", f"--user-data-dir={prof}", f"--window-size={SIZE[0]},{SIZE[1]}", "--no-first-run", "--no-default-browser-check",
                          "--disable-background-networking", "--disable-component-update", "--disable-sync", "--mute-audio", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        f, end = os.path.join(prof, "DevToolsActivePort"), time.time() + 30
        while not (os.path.exists(f) and open(f).read().count("\n")):
            if time.time() > end:
                raise TimeoutError("Chrome did not start")
            time.sleep(0.05)
        port = open(f).read().split()[0]
        page = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if t["type"] == "page")
        t = Tab(page["webSocketDebuggerUrl"])
        for d in ("Page", "Runtime", "Network", "Log"):
            t.call(d + ".enable")
        t.call("Network.setCacheDisabled", cacheDisabled=True)
        t.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1], deviceScaleFactor=1, mobile=False)
        t.call("Page.navigate", url=url)
        t.until("!!window.preview?.ready")
        r, st = {"info": t.js("preview.info()"), "states": {}}, lambda: t.js("preview.state()")
        r["states"]["start"] = st()
        # Motion: the clip runs, the spring bones move relative to their parent joints (metres), Pause stops both.
        a = t.js("preview.springs()")
        r["paced"] = t.js("new Promise(ok=>{const g=[];let l=0;const f=n=>{if(l)g.push(n-l);l=n;g.length<90?requestAnimationFrame(f):ok(g)};requestAnimationFrame(f)})")
        b = t.js("preview.springs()")
        r["springs_moved"] = {k: sum(max(abs(x - y) for x, y in zip(p1, q1)) > 1e-4 for p1, q1 in zip(a[k], b[k])) for k in a}
        for i in range(6):                                                                     # clicks while the clip plays
            t.click("jacket-off")
            if not i:
                r["states"]["jacket_off"] = st()
            t.click("jacket-on")
        r["states"]["jacket_on_again"] = st()
        t.click("style-untucked")
        r["states"]["untucked"] = st()
        t.click("jacket-off")
        r["states"]["untucked_jacket_off"] = st()
        t.click("jacket-on")
        for _ in range(4):
            t.click("style-tucked"), t.click("style-untucked")
        t.click("style-tucked")
        t.click("motion-pause")
        s1 = st()
        time.sleep(0.3)
        s2 = st()
        r["states"]["paused"], r["pause_holds_the_clock"] = s2, s1["t"] == s2["t"]
        if first:
            t.picture("tucked_front", 0), t.picture("tucked_walk", 10, (28, 0)), t.picture("tucked_back", 0, (180, 0))
            t.click("jacket-off")
            t.picture("jacket_off_front", 0), t.picture("jacket_off_walk", 10, (28, 0))
            t.click("jacket-on"), t.click("style-untucked")
            t.picture("untucked_front", 0), t.picture("untucked_walk", 10, (28, 0)), t.picture("untucked_close", 0, (22, 4, 2))
            t.click("jacket-off")
            t.picture("untucked_jacket_off", 0)
            t.click("jacket-on"), t.click("style-tucked")
            t.picture("tucked_close", 0, (22, 4, 2))
        t.click("view-combined")
        r["states"]["combined"] = st()
        x0 = t.js("[...document.querySelectorAll('#jacket-off,#style-untucked,#motion-play')].every(b=>b.disabled)")
        r["outfit_buttons_off_in_combined_view"] = x0
        if first:
            for n, look in (("front", (0, 0)), ("right45", (45, 0)), ("back", (180, 0)), ("left45", (-45, 0)), ("above", (0, 45)), ("below", (0, -30))):
                t.picture("combined_" + n, None, look)
        t.click("view-outfit")
        r["states"]["back_to_outfit"] = st()
        t.click("motion-play")
        s1 = st()
        time.sleep(0.2)
        r["play_runs_the_clock"] = st()["t"] > s1["t"]
        r["timings"] = t.js("preview.timings")
        E = t.events
        r["requests"] = [e["params"]["request"]["url"] for e in E if e["method"] == "Network.requestWillBeSent"]
        r["failed_requests"] = [e["params"].get("errorText") for e in E if e["method"] == "Network.loadingFailed"]
        r["console"] = [f"{e['params']['type']}: " + " ".join(str(v.get("value", v.get("description"))) for v in e["params"]["args"]) for e in E if e["method"] == "Runtime.consoleAPICalled"]
        r["exceptions"] = [json.dumps(e["params"])[:400] for e in E if e["method"] == "Runtime.exceptionThrown"]
        r["browser_log"] = [f"{e['params']['entry']['level']}: {e['params']['entry']['text']}" for e in E if e["method"] == "Log.entryAdded"]
        r["message_shown"] = t.js("!document.getElementById('message').hidden")
        # Known answer, after all records were taken: an outside host really cannot be reached and really is seen by the recorder.
        k = len(t.events)
        r["control_outside_host_blocked"] = t.js("fetch('https://example.com/').then(()=>false,()=>true)")
        r["control_request_seen"] = any(e["method"] == "Network.requestWillBeSent" and "example.com" in e["params"]["request"]["url"] for e in t.events[k:])
        return r
    finally:
        p.terminate()
        p.wait(20)
        shutil.rmtree(prof, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.path.join(ROOT, "deliverables", "multi_layer_web_share"))
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    chrome = next(c for c in CHROME if c and os.path.exists(c))
    shutil.rmtree(os.path.join(OUT, "shots"), ignore_errors=True)
    os.makedirs(os.path.join(OUT, "shots"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=a.dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/"
    runs = [session(chrome, url, i == 0) for i in range(a.repeats)]
    srv.shutdown()
    r = runs[0]
    outside = [u for x in runs for u in x["requests"] if not u.startswith((url, "blob:" + url, "data:"))]
    noisy = lambda key, bad: [s for x in runs for s in x[key] if s.startswith(bad)]
    ms = {}
    for k in r["timings"]:
        v = [y for x in runs for y in x["timings"][k]]
        ms[k + "_ms"] = {"median": round(statistics.median(v), 1), "max": round(max(v), 1), "n": len(v)}
    files = json.load(open(os.path.join(OUT, "build", "files.json")))
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    src = os.path.join(ROOT, "outputs", "multi_layer", "phase3", "glb")
    for n, m in files.items():
        f = os.path.join(a.dir, n)
        assert os.path.getsize(f) == m["size_bytes"], n
        m["sha256"] = sha(f)
        if n != "outfit_3layer_combined.glb":
            m["byte_copy_of"] = "outputs/multi_layer/phase3/glb/" + ("" if n == "body.glb" else "arch_a_") + n
            assert sha(os.path.join(ROOT, m["byte_copy_of"])) == m["sha256"], n
    every = {os.path.relpath(os.path.join(d, f), a.dir): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.dir) for f in fs if f not in ("package_metrics.json", "multi_layer_web_preview_sheet.png", ".DS_Store")}
    gaps = [g for x in runs for g in x["paced"]]
    out = {"files": files, "package_mb": {"all_page_files": round(sum(every.values()) / 1e6, 3), "first_view_download": round(sum(v for k, v in every.items() if k not in ("top_untucked.glb", "outfit_3layer_combined.glb", "vendor/draco/draco_decoder.js") and "LICENSE" not in k and "THIRD" not in k) / 1e6, 3)},
           "browser": {**r["info"], "software_renderer": bool(SOFTWARE.search(r["info"]["renderer"])), "viewport_px": SIZE, "fresh_browsers": a.repeats, "chrome_flags": "--headless=new --use-angle=metal --host-resolver-rules='MAP * ~NOTFOUND , EXCLUDE 127.0.0.1'"},
           "timing": {"note": "local server, no cache; toggles and swaps are real button clicks while the clip plays, from the click handler until the GPU has finished the new picture; load times include download from 127.0.0.1, Draco and image decode", **ms,
                      "displayed_frame_interval_ms": {"median": round(statistics.median(gaps), 2), "p95": round(sorted(gaps)[int(len(gaps) * 0.95)], 2), "n": len(gaps)}},
           "offline": {"external_requests": len(outside), "external_urls": outside, "requests_per_run": [len(x["requests"]) for x in runs], "local_files_requested": sorted({p for p, _ in Quiet.served}), "http_errors": [s for s in Quiet.served if s[1] >= 400], "failed_requests": [f for x in runs for f in x["failed_requests"]],
                       "control_outside_host_blocked": all(x["control_outside_host_blocked"] for x in runs), "control_request_seen_by_recorder": all(x["control_request_seen"] for x in runs)},
           "console": {"errors": len(noisy("console", "error")) + len(noisy("browser_log", "error")) + sum(len(x["exceptions"]) for x in runs), "warnings": len(noisy("console", "warning")) + len(noisy("browser_log", "warning")), "messages": sorted({s for x in runs for s in x["console"] + x["browser_log"] + x["exceptions"]}), "error_box_shown": any(x["message_shown"] for x in runs)},
           "interaction": {"states": r["states"], "states_equal_in_all_runs": all({k: v["drawn"] for k, v in x["states"].items()} == {k: v["drawn"] for k, v in r["states"].items()} for x in runs), "spring_bones_moving": r["springs_moved"],
                           "pause_holds_the_clock": all(x["pause_holds_the_clock"] for x in runs), "play_runs_the_clock": all(x["play_runs_the_clock"] for x in runs), "outfit_buttons_off_in_combined_view": r["outfit_buttons_off_in_combined_view"]}}
    json.dump(out, open(os.path.join(a.dir, "package_metrics.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
