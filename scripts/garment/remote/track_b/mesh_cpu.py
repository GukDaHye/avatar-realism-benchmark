#!/usr/bin/env python3
"""CPU stages of GarmentSewer (official functions), one process per pattern with a timeout.  mesh_cpu.py boxmesh|sew <dir>"""
import glob
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WT = "/home/higgs/garment-bench/worktrees/garment-track-b"
ROOT = f"{WT}/vendor/garment-gen"
LIMIT = 45  # seconds; a valid pattern needs about 2


def boxmesh(spec):
    import numpy as np
    from swifttailor.garmentsewer.gim.boxmesh_prep import prepare_companions
    from swifttailor.garmentsewer.gim.conditioning import spec_to_gs_inputs
    from swifttailor.garmentsewer.gim.unwarping import create_gim_from_ply_texture
    b = spec.replace("_specification.json", "")
    prepare_companions(spec, f"{ROOT}/GarmentCode", f"{ROOT}/configs/garmentcode/default_sim_props.yaml", overwrite=True)
    g = spec_to_gs_inputs(spec)
    flat = create_gim_from_ply_texture(b + "_boxmesh.obj", b + "_texture.png", b + "_sim_segmentation.txt", b + "_flat.npz", island_padding_percent=4, min_uv_size=512)
    np.savez_compressed(b + "_flat.npz", flat=(flat[:, :, :3] * 600 - 300).astype(np.float32))
    from swifttailor.garmentsewer import pipeline as gs
    np.savez_compressed(b + "_label.npz", label=np.round(g["condition"][:, :, 2] * g["occupancy"] * gs.max_panels()).astype(np.int16))
    np.savez_compressed(b + "_cond.npz", cond=g["condition"][:, :, 2] * g["occupancy"], occupancy=g["occupancy"], stitching=g["stitching"])


def sew(gim):
    import numpy as np
    from swifttailor.garmentsewer.gim.remeshing import MAX_BUCKET, create_obj_from_gim
    b, z = gim.replace("_gim.npz", ""), np.load(gim)
    create_obj_from_gim(gim=z["gim"], occupancy=z["occupancy"], stitching_map=z["stitching"], max_bucket=MAX_BUCKET, use_texture=True, saving_path=b + ".obj", spec_path=b + "_specification.json")


if sys.argv[1].startswith("one-"):
    os.chdir(ROOT)
    globals()[sys.argv[1][4:]](sys.argv[2])
    sys.exit()

stage, d = sys.argv[1], os.path.abspath(sys.argv[2])
files = sorted(glob.glob(f"{d}/*/*" + {"boxmesh": "_specification.json", "sew": "_gim.npz"}[stage]))


def one(f):
    t = time.time()
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "one-" + stage, f], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         env=os.environ | {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""})
    try:
        o, _ = p.communicate(timeout=LIMIT)
        s = "ok" if p.returncode == 0 else ("failed: " + o.strip().split("\n")[-1])[:200]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        s = f"timeout after {LIMIT} s"
    return os.path.basename(os.path.dirname(f)), {"status": s, "sec": round(time.time() - t, 1)}


with ThreadPoolExecutor(12) as ex:
    r = dict(ex.map(one, files))
json.dump(r, open(f"{d}/{stage}_status.json", "w"), indent=1)
print(json.dumps({"ok": sum(x["status"] == "ok" for x in r.values()), "bad": {k: x["status"] for k, x in r.items() if x["status"] != "ok"}}))
