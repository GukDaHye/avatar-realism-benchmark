#!/usr/bin/env python3
"""TRELLIS.2-4B 1024^3 on ONE photo (Gate 1 front_cutout_rgba.png): official weights, bf16 flow models, no nvdiffrast, no cuBVH, no RMBG-2.0.

  gpu_lock_h200.sh python3 vram_monitor_tee.py --out-json m.json -- envs/trellis2/bin/python run_trellis2_tee.py \\
      --front front_cutout_rgba.png --out outputs/track_a/raw [--seeds 42] [--low-vram] [--timing-only]

Writes <out>/seed<k>/ovoxel.pt (mesh + PBR voxels), input_1024.png is NOT kept. The first inference gives the cold start, the
measured ones run with the models resident. Every file Python opens is audited: a path that names a back photo stops the run.
"""
import time

T_IMPORT = time.time()
import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["HF_HUB_OFFLINE"] = "1"  # nothing is downloaded during a measured run
GB = "/home/higgs/garment-tee-bench"
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["GARMENT_STAGING_DIR"] = f"{GB}/tmp/inputs"
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "garment", "remote", "phase1"), f"{GB}/worktrees/track_a/vendor/TRELLIS.2"]

BACK = re.compile(r"(tee_lettering_back|back_delit|back_cutout|back_mask|inferred_back)", re.I)
OPENED = {"events": 0, "back_photo": []}


def watch(event, args):
    if event == "open":
        OPENED["events"] += 1
        if BACK.search(str(args[0])):
            OPENED["back_photo"].append(str(args[0]))
            raise PermissionError(f"Mode 1 must not open {args[0]}")


sys.addaudithook(watch)
# Neither module exists in this environment (setup_env.sh removes both). The stubs keep a stock checkout from importing them.
sys.modules["o_voxel.postprocess"] = types.ModuleType("o_voxel.postprocess")
sys.modules["cumesh.bvh"] = types.ModuleType("cumesh.bvh")
sys.modules["cumesh.bvh"].cuBVH = None
# The background remover (loads briaai/RMBG-2.0, CC BY-NC): the wrapper file is not imported either.
sys.modules["trellis2.pipelines.rembg"] = types.ModuleType("trellis2.pipelines.rembg")
sys.modules["trellis2.pipelines.rembg"].BiRefNet = lambda **_: None


class AttrDict(dict):
    """Own replacement for easydict (LGPL-3.0), which TRELLIS.2 and o_voxel import."""

    def __init__(self, *a, **k):
        super().__init__()
        self.update(*a, **k)

    def update(self, *a, **k):
        for n, x in dict(*a, **k).items():
            self[n] = x

    def __setitem__(self, n, x):
        super().__setitem__(n, AttrDict(x) if type(x) is dict else x)

    def __getattr__(self, n):
        try:
            return self[n]
        except KeyError as e:
            raise AttributeError(n) from e

    __setattr__ = __setitem__


sys.modules["easydict"] = types.ModuleType("easydict")
sys.modules["easydict"].EasyDict = AttrDict
sys.modules["plyfile"] = types.ModuleType("plyfile")  # GPL-3.0; o_voxel imports it for .ply files, which nothing here reads or writes

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import hygiene  # noqa: E402

MODEL = "microsoft/TRELLIS.2-4B"
BANNED = ("nvdiffrast", "nvdiffrec", "_cubvh", "cubvh", "CGAL", "BiRefNet", "RMBG", "plyfile", "easydict")


def process_start():
    with open("/proc/self/stat") as f:
        ticks = int(f.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/uptime") as f:
        return time.time() - (float(f.read().split()[0]) - ticks / os.sysconf("SC_CLK_TCK"))


def square(path):
    """What Trellis2ImageTo3DPipeline.preprocess_image does for an image with alpha: scale, square crop, black background."""
    im = Image.open(path).convert("RGBA")
    s = min(1, 1024 / max(im.size))
    im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    ys, xs = np.where(np.array(im)[:, :, 3] > 0.8 * 255)
    cx, cy, h = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, int(max(np.ptp(xs), np.ptp(ys))) // 2
    a = np.array(im.crop((cx - h, cy - h, cx + h, cy + h))).astype(np.float32) / 255
    return Image.fromarray((a[:, :, :3] * a[:, :, 3:] * 255).astype(np.uint8))


def load(low_vram):
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    p = Trellis2ImageTo3DPipeline.from_pretrained(MODEL)
    p.low_vram = low_vram
    p.cuda()
    assert p.rembg_model is None
    return p


def infer(pipe, image, seed):
    torch.cuda.synchronize()
    t = time.time()
    mesh, (_, _, res) = pipe.run(image, seed=seed, preprocess_image=False, pipeline_type="1024_cascade", return_latent=True)
    torch.cuda.synchronize()
    return mesh[0], res, time.time() - t


def loaded():
    """Top-level Python modules with a file, and banned names in modules or mapped libraries (stubs have no file)."""
    mods = {n: getattr(m, "__file__", None) for n, m in list(sys.modules.items()) if m is not None}
    with open("/proc/self/maps") as f:
        libs = sorted({x.split()[-1] for x in f if "/" in x and ".so" in x})
    hit = [f"module {n}" for n, p in mods.items() if p and any(b.lower() in (n + p).lower() for b in BANNED)]
    hit += [f"library {p}" for p in libs if any(b.lower() in os.path.basename(p).lower() for b in BANNED)]
    return sorted({n.split(".")[0] for n, p in mods.items() if p and "site-packages" in p}), libs, hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--repeat", type=int, default=1, help="warm runs per seed")
    ap.add_argument("--low-vram", action="store_true", help="official offloading mode")
    ap.add_argument("--timing-only", action="store_true")
    a = ap.parse_args()
    if BACK.search(a.front):
        raise SystemExit("only the front cutout is allowed")
    t0, seeds = process_start(), [int(s) for s in a.seeds.split(",")]
    st = {"pipeline": "1024_cascade", "low_vram": a.low_vram, "seeds": {}}
    with hygiene.staged_job("track_a_mode1") as job:
        shutil.copy(a.front, f"{job}/front.png")
        t1 = time.time()
        pipe = load(a.low_vram)
        torch.cuda.synchronize()
        st["boot_and_import_sec"], st["model_load_sec"] = round(t1 - t0, 2), round(time.time() - t1, 2)
        st["models_resident_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        st["dtypes"] = {k: sorted({str(p.dtype) for p in m.parameters()}) for k, m in pipe.models.items()}
        image = square(f"{job}/front.png")
        st["input_px"] = list(image.size)
        infer(pipe, image, seeds[0])
        cold, warm = time.time() - t0, []
        for s in seeds:
            for _ in range(a.repeat):
                torch.cuda.reset_peak_memory_stats()
                mesh, res, sec = infer(pipe, image, s)
                warm.append(round(sec, 2))
            r = {"warm_infer_sec": warm[-a.repeat:], "resolution": res, "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                 "raw_poly_count": len(mesh.faces), "raw_vertices": len(mesh.vertices), "voxels": len(mesh.coords)}
            if not a.timing_only:
                d = f"{a.out}/seed{s}"
                os.makedirs(d, exist_ok=True)
                torch.save({"v": mesh.vertices, "f": mesh.faces, "voxel_size": mesh.voxel_size, "coords": mesh.coords.short(),
                            "attrs": (mesh.attrs.clamp(0, 1) * 255).round().byte(), "shape": list(mesh.voxel_shape)}, f"{d}/ovoxel.pt")
                with open(f"{d}/raw_info.json", "w") as f:
                    json.dump(r, f, indent=1)
            st["seeds"][s] = r
            print(s, json.dumps(r), flush=True)
            del mesh
            torch.cuda.empty_cache()
    st["temp_input_residuals"] = hygiene.residuals(job)
    st["loaded_packages"], st["mapped_libraries"], st["banned_loaded"] = loaded()
    st["banned_importable"] = [m for m in ("nvdiffrast", "nvdiffrec_render", "cumesh._cubvh") if importlib.util.find_spec(m)]
    st["file_open_events"], st["back_photo_opened"] = OPENED["events"], OPENED["back_photo"]
    st["cold_start_sec"], st["warm_infer_sec"], st["warm_all_sec"] = round(cold, 2), round(float(np.median(warm)), 2), warm
    if os.environ.get("TEE_STATS_JSON"):
        with open(os.environ["TEE_STATS_JSON"], "w") as f:
            json.dump(st, f)


if __name__ == "__main__":
    main()
