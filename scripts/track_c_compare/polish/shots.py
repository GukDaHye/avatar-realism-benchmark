#!/usr/bin/env python3
"""Fixed-camera pictures of a share folder in real headless Chrome <model-viewer>, outside hosts blocked. Mac, standard library only.
  shots.py <share folder> <out folder> [--only tee,outfit,trackA] [--views name,name]
The cameras below are used for BEFORE and AFTER alike, so the pictures can be laid side by side pixel for pixel."""
import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "track_c_compare"))
import capture as C  # noqa: E402

FILES = {"tee": 0, "trackA": 1, "outfit": 2}
# name: (orbit, target, field of view). Distances in metres from the target.
TEE = {"front": ("0deg 84deg 1.75m", "0m 0m 0m", "30deg"), "left45": ("-45deg 84deg 1.75m", "0m 0m 0m", "30deg"), "side": ("-90deg 84deg 1.75m", "0m 0m 0m", "30deg"), "back": ("180deg 84deg 1.75m", "0m 0m 0m", "30deg"),
       "lettering": ("0deg 88deg 1.05m", "0m 0m 0m", "30deg"), "macro_lettering": ("-8deg 88deg 0.62m", "0.02m 0.0m 0.12m", "14deg"), "macro_back": ("188deg 86deg 0.75m", "0m 0.02m -0.1m", "20deg"),
       "weave_script": ("0deg 88deg 0.6m", "0.03m 0.035m 0.12m", "6deg"), "weave_back": ("180deg 88deg 0.6m", "0.03m 0.0m -0.12m", "6deg")}
OUTFIT = {"front": ("0deg 84deg 3.2m", "0m 0m 0m", "30deg"), "left45": ("-45deg 84deg 3.2m", "0m 0m 0m", "30deg"), "side": ("-90deg 84deg 3.2m", "0m 0m 0m", "30deg"), "back": ("180deg 84deg 3.2m", "0m 0m 0m", "30deg"),
          "lettering": ("0deg 88deg 1.15m", "0m 0.42m 0m", "30deg"), "macro_lapel": ("-18deg 86deg 1.0m", "0.09m 0.42m 0.1m", "24deg"), "macro_welt": ("38deg 84deg 0.9m", "0.15m 0.43m 0.06m", "22deg"), "right45": ("45deg 84deg 3.2m", "0m 0m 0m", "30deg"), "macro_pocket": ("-24deg 84deg 0.9m", "0.15m 0.17m 0.1m", "20deg"),
          "macro_pleats": ("-10deg 86deg 1.0m", "0.02m 0.02m 0.1m", "24deg"), "macro_twill": ("-30deg 88deg 0.6m", "0.13m -0.25m 0.1m", "12deg"), "macro_sleeve": ("-80deg 84deg 1.0m", "0.25m 0.25m 0m", "26deg"),
          "weave_trousers": ("-10deg 88deg 0.6m", "0.09m -0.3m 0.1m", "7deg"), "weave_waist": ("0deg 86deg 0.6m", "0.055m 0.215m 0.13m", "10deg"), "weave_flap": ("-50deg 86deg 0.7m", "-0.17m 0.14m 0.1m", "9deg"), "weave_lapel": ("25deg 86deg 0.7m", "0.13m 0.47m 0.09m", "9deg")}
VIEWS = {"tee": TEE, "trackA": TEE, "outfit": OUTFIT}


def look(t, orbit, target, fov):
    t.call("Input.dispatchMouseEvent", type="mouseMoved", x=C.SIZE - 20, y=C.SIZE - 20)
    t.js(f"(async()=>{{const v=document.getElementById('viewer');v.removeAttribute('auto-rotate');v.setAttribute('min-camera-orbit','auto 10deg 0.2m');v.setAttribute('min-field-of-view','3deg');v.resetTurntableRotation(0);v.cameraTarget='{target}';v.cameraOrbit='{orbit}';v.fieldOfView='{fov}';await v.updateComplete;v.jumpCameraToGoal();for(let i=0;i<4;i++)await new Promise(requestAnimationFrame)}})()")
    return t.js("(()=>{const v=document.getElementById('viewer'),o=v.getCameraOrbit();return [+(o.theta*180/Math.PI).toFixed(2),+(o.phi*180/Math.PI).toFixed(2),+o.radius.toFixed(4),+v.getFieldOfView().toFixed(2)]})()")


CLIP = """(async()=>{const b=await createImageBitmap(await document.getElementById('viewer').toBlob({mimeType:'image/png'})),c=new OffscreenCanvas(b.width,b.height).getContext('2d',{willReadFrequently:true});c.drawImage(b,0,0);
const d=c.getImageData(0,0,b.width,b.height).data;let n=0,w=0,hi=0;const h=new Float64Array(256);for(let i=0;i<d.length;i+=4)if(d[i+3]===255){n++;const m=Math.min(d[i],d[i+1],d[i+2]);h[m]++;if(m>=250)w++;if(m>hi)hi=m}
const q=p=>{let s=0;for(let i=0;i<256;i++){s+=h[i];if(s>=p*n)return i}};return {garment_px:n,clipped_white_pct:100*w/n,brightest_min_channel:hi,min_channel_p5_p50_p95:[q(.05),q(.5),q(.95)]}})()"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"), ap.add_argument("out"), ap.add_argument("--only", default="tee,trackA,outfit"), ap.add_argument("--views", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C.OUT = tempfile.mkdtemp()
    os.makedirs(C.OUT + "/shots")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(C.Files, directory=a.folder))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    prof = tempfile.mkdtemp(prefix="polish_")
    chrome = next(c for c in C.CHROME if c and os.path.exists(c))
    p = subprocess.Popen([chrome, "--headless=new", "--use-angle=metal", "--remote-debugging-port=0", f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update",
                          "--disable-sync", "--mute-audio", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = {}
    try:
        f, end = prof + "/DevToolsActivePort", time.time() + 30
        while not (os.path.exists(f) and open(f).read().count("\n")):
            if time.time() > end:
                raise TimeoutError("Chrome did not start")
            time.sleep(0.05)
        t = C.Tab(next(x for x in json.load(urllib.request.urlopen(f"http://127.0.0.1:{open(f).read().split()[0]}/json")) if x["type"] == "page")["webSocketDebuggerUrl"])
        for d in ("Page", "Runtime"):
            t.call(d + ".enable")
        t.call("Emulation.setDeviceMetricsOverride", width=C.SIZE, height=C.SIZE, deviceScaleFactor=2, mobile=False)
        t.call("Page.addScriptToEvaluateOnNewDocument", source=C.HOOK)
        t.call("Page.navigate", url=f"http://127.0.0.1:{srv.server_port}/")
        t.until("window.__loads?.length>0")
        for k in a.only.split(","):
            i = FILES[k]
            if t.js(C.button(i) + ".getAttribute('aria-pressed')") != "true":
                C.switch(t, i)
            time.sleep(1.6)
            for v, cam in VIEWS[k].items():
                if a.views and v not in a.views.split(","):
                    continue
                info[f"{k}_{v}"] = {"camera_theta_phi_radius_fov": look(t, *cam), "target": cam[1], **t.js(CLIP)}
                t.js("document.querySelectorAll('.bar, nav, header, #rotate, #reset, [data-src]').forEach(e=>e.style.visibility='hidden')")
                C.shot(t, f"{k}_{v}")
                t.js("document.querySelectorAll('.bar, nav, header, #rotate, #reset, [data-src]').forEach(e=>e.style.visibility='')")
                shutil.move(f"{C.OUT}/shots/{k}_{v}.png", f"{a.out}/{k}_{v}.png")
    finally:
        p.terminate(), p.wait(20)
        shutil.rmtree(prof, ignore_errors=True), shutil.rmtree(C.OUT, ignore_errors=True)
        srv.shutdown()
    json.dump(info, open(a.out + "/shots.json", "w"), indent=1)
    for k, v in info.items():
        print(k, v["camera_theta_phi_radius_fov"], round(v["clipped_white_pct"], 4), v["min_channel_p5_p50_p95"])


if __name__ == "__main__":
    main()
