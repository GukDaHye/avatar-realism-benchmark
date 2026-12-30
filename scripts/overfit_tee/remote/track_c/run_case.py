#!/usr/bin/env python3
"""One case on the H200: stage inputs, convert under the GPU lock and the VRAM monitor, Draco, .blend, extra metrics. Standard library only.

  run_case.py --mode mode1|mode2 [--once]

Mode 1 staging never opens a back-photo product: tee_meta.json is cut to its front part here, before the conversion process exists.
Staged inputs are deleted on success, failure and SIGTERM.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys

GB = "/home/higgs/garment-tee-bench"
HERE = os.path.dirname(os.path.abspath(__file__))
TEE = os.path.join(HERE, "..", "..")
G1 = f"{GB}/outputs/gate1"
FILES = {"mode1": ["front_delit_2k.png", "front_ink_mask_2k.png", "mode1_inferred_back_2k.png"], "mode2": ["front_delit_2k.png", "front_ink_mask_2k.png", "back_delit_2k.png"]}
LICENSES = [("warp-lang", "Apache-2.0"), ("numpy", "BSD-3-Clause"), ("scipy", "BSD-3-Clause"), ("pillow", "MIT-CMU"), ("CPython", "PSF"), ("CUDA runtime in the Warp wheel", "NVIDIA-CUDA-Runtime"),
            ("google/gnm-v4 body surface", "Apache-2.0"), ("gltf-transform", "MIT"), ("draco3dgltf", "Apache-2.0"), ("Node.js", "MIT"),
            ("facebook/sam2.1-hiera-large (Gate 1 inputs)", "Apache-2.0"), ("three.js, react, react-dom, @react-three/fiber (viewer)", "MIT")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=list(FILES))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    out, staged = f"{GB}/outputs/track_c/{a.mode}", f"{GB}/tmp/inputs/track_c_{a.mode}_{os.getpid()}"
    os.makedirs(out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    try:
        os.makedirs(staged)
        for f in FILES[a.mode]:
            shutil.copy(f"{G1}/cutouts/{f}", staged)
        with open(f"{G1}/tee_meta.json") as f:
            meta = json.load(f)
        with open(f"{staged}/meta.json", "w") as f:
            json.dump({"units": meta["units"], "front": meta["front"], **({"back": meta["back"]} if a.mode == "mode2" else {})}, f)
        subprocess.run([f"{TEE}/gpu_lock_h200.sh", sys.executable, f"{TEE}/remote/vram_monitor_tee.py", "--out-json", f"{out}/vram_convert.json", "--label", f"track_c_{a.mode}", "--timeout-sec", "900", "--",
                        f"{GB}/envs/warp/bin/python", "-B", f"{HERE}/convert_tee.py", "--mode", a.mode, "--staged", staged, "--out", out, *(["--once"] if a.once else [])], check=True)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    node = f"{GB}/worktrees/track_c/draco"
    os.makedirs(node, exist_ok=True)
    shutil.copy(f"{HERE}/draco_hq.mjs", node)
    if not os.path.lexists(f"{node}/node_modules"):
        os.symlink(f"{GB}/tools/draco/node_modules", f"{node}/node_modules")
    glb = f"{out}/track_c_{a.mode}.glb"
    jobs = [subprocess.Popen([f"{GB}/tools/build/bin/node", f"{node}/draco_hq.mjs", f"{out}/plain.glb", glb]),
            subprocess.Popen([f"{GB}/tools/bin/render-python", f"{HERE}/author_blend.py", "--dir", out, "--blend", f"{out}/track_c_{a.mode}.blend"])]
    if any([j.wait() for j in jobs]):
        raise SystemExit("export failed")
    os.remove(f"{out}/plain.glb")
    load = lambda n: json.load(open(f"{out}/{n}"))
    c, v = load("convert.json"), load("vram_convert.json")
    extra = {**{k: v[k] for k in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "cold_start_sec", "warm_infer_sec")}, "raw_poly_count": c["sim_triangles"], "loaded_modules": c["loaded_modules"],
             "licenses": [{"name": n, "license": l} for n, l in LICENSES] + [{"name": "Blender / bpy 5.2.6 (.blend authoring and /verify)", "license": "GPL-3.0-or-later", "role": "verification_only"}]}
    with open(f"{out}/extra.json", "w") as f:
        json.dump(extra, f, indent=1)
    print(f"{glb} {os.path.getsize(glb) / 1e6:.3f} MB  {c['web_triangles']} triangles")


if __name__ == "__main__":
    main()
