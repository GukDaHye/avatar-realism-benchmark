#!/usr/bin/env python3
"""Final check of deliverables/track_c_web_share in real headless Chrome with outside hosts blocked, and package_metrics.json. Mac, standard library only.
Needs outputs/track_c_polish/after/{facts,geometry}.json, build/*.json (final.sh) and shots.json."""
import functools
import http.server
import json
import os
import shutil
import sys
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "track_c_compare"))
import capture as C  # noqa: E402
from check_baseline import check  # noqa: E402

A = os.path.join(ROOT, "outputs", "track_c_polish", "after")
load = lambda *p: json.load(open(os.path.join(A, *p)))


def main():
    C.OUT = os.path.join(A, "page")
    shutil.rmtree(C.OUT, ignore_errors=True)
    os.makedirs(C.OUT + "/shots")
    chrome = next(c for c in C.CHROME if c and os.path.exists(c))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(C.Files, directory=C.DIR))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/"
    runs = [C.session(chrome, url, i == 0) for i in range(3)]
    srv.shutdown()
    r, facts, geo, shots = runs[0], load("facts.json"), load("geometry.json"), load("shots", "shots.json")
    outside = [u for x in runs for u in x["requests"] if not u.startswith((url, "blob:" + url, "data:"))]
    st = lambda v: {"median": round(sorted(v)[len(v) // 2], 1), "max": round(max(v), 1), "n": len(v)}
    models = {}
    for m, key in zip(C.MODELS, ("tee", "trackA", "outfit")):
        assert os.path.getsize(os.path.join(C.DIR, m)) == facts[m]["size_bytes"] == geo[m]["size_bytes"], m
        views = {k.split("_", 1)[1]: v for k, v in shots.items() if k.startswith(key + "_")}
        g = {k: v for k, v in geo[m].items() if k != "images"}
        models[m] = {**g, **facts[m], "rendered_clipped_white_pct": {k: round(v["clipped_white_pct"], 4) for k, v in views.items()}, "rendered_clipped_white_pct_page_views": {k.split(":")[1]: round(v["clipped_white_pct"], 4) for k, v in r["clipped"].items() if k.startswith(m)},
                     "brightest_min_channel_0_255": max(v["brightest_min_channel"] for v in views.values())}
        if key != "trackA":
            models[m]["penetration"], models[m]["build"] = load("build", f"measure_{key}.json"), load("build", f"{key}_export.json")
    old = json.load(open(os.path.join(ROOT, "outputs", "track_c_polish", "before", "package", "package_metrics.json")))["models"][C.MODELS[1]]
    models[C.MODELS[1]]["sha256_before"], models[C.MODELS[1]]["unchanged"] = old["sha256"], old["sha256"] == facts[C.MODELS[1]]["sha256"]
    models[C.MODELS[1]]["recentring"] = old["recentring"]
    page = open(os.path.join(C.DIR, "index.html")).read()
    attr = lambda k: page.split(k + '="')[1].split('"')[0]
    logs = sorted({s for x in runs for s in x["console"]})
    out = {"note": "Measurements only, no verdict.", "created_at": time.strftime("%F %T%z"), "models": models, "default_model": r["default_model"], "track_a_baseline_files": check(),
           "lighting": {**load("build", "hdr.json"), "file": "studio_raking.hdr", **{k: attr(k) for k in ("environment-image", "tone-mapping", "exposure", "shadow-intensity")}}, "weave_tiles": load("build", "weave.json"),
           "page": {**r["webgl"], "software_renderer": bool(C.SOFTWARE.search(r["webgl"]["renderer"])), "fresh_browsers": len(runs), "viewport_css_px": C.SIZE, "device_scale_factor": 2, "chrome_flags": "--headless=new --use-angle=metal --host-resolver-rules='MAP * ~NOTFOUND , EXCLUDE 127.0.0.1'", "first_model_ms": st([x["first_model_ms"] for x in runs]),
                    "switch_again_ms": {m: st([v for x in runs for v in x["switch_again_ms"][m]]) for m in C.MODELS}, "auto_rotate_turns": all(x["auto_rotate_turns"] for x in runs), "auto_rotate_stops": all(x["auto_rotate_stops"] for x in runs), "reset_view_ok": all(x["reset_view_ok"] for x in runs), "phone_390px_overflows": r["phone_page_overflows"]},
           "cameras": {k: [v["camera_theta_phi_radius_fov"], v["target"]] for k, v in shots.items()}, "external_requests": len(outside), "external_urls": outside, "control_outside_host_blocked": all(x["control_blocked"] for x in runs), "control_request_seen_by_recorder": all(x["control_seen"] for x in runs),
           "http_errors": [s for s in C.Files.served if s[1] >= 400], "failed_requests": [f for x in runs for f in x["failed"]], "console_errors": sum(s.startswith(("error", "assert")) for x in runs for s in x["console"]), "console_messages": logs, "error_box_shown": any(x["error_box_shown"] for x in runs), "local_files_requested": sorted({p for p, _ in C.Files.served})}
    json.dump(out, open(os.path.join(C.DIR, "package_metrics.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("models", "cameras", "weave_tiles")}, indent=1))


if __name__ == "__main__":
    main()
