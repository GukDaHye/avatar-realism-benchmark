#!/usr/bin/env python3
"""SAM 3D Objects, front photo + mask -> raw mesh with vertex colours. envs/track_d, under the GPU lock and vram_monitor_h200.py.

  infer_sam3d_objects.py --garment blazer --inputs <shared gate1_garment> --photos <assets/samples> --out <dir> [--seed 42]

Official Inference class, config, weights, step counts and float16. Two deliberate differences, both recorded in the output:
  - only the mesh decoder runs. The GLB of the public API takes its vertex colours from the mesh decoder too, so the mesh is the same;
    the Gaussian decoders are not loaded because their helper code (general_utils.py, gaussian_render.py) is Inria non-commercial code.
    Every function of these two files is replaced by one that raises, so a finished run proves that none was executed.
  - the garment pixels are the Gate 1 de-lit ones on the untouched photo background (the pointmap model sees the whole scene).
The image is composed in memory: no temporary input file is written.
"""
import argparse
import glob
import json
import os
import sys
import time
import types

T0 = time.time()
GB = "/home/higgs/garment-bench"
SRC = f"{GB}/worktrees/garment-track-d/vendor/sam-3d-objects"
PHOTO = {"blazer": "garment_top_blazer", "skirt": "garment_bottom_skirt", "shirt": "garment_wrinkled_photo"}


def block_nc_code():
    """Makes every function defined in the two Inria files raise. Returns their names."""
    from sam3d_objects.model.backbone.tdfy_dit.renderers import gaussian_render
    from sam3d_objects.model.backbone.tdfy_dit.representations.gaussian import general_utils

    def blocked(*a, **k):
        raise RuntimeError("Inria non-commercial code was called")
    names = []
    for mod in (gaussian_render, general_utils):
        owners = [mod] + [c for c in vars(mod).values() if isinstance(c, type) and c.__module__ == mod.__name__]
        for o in owners:
            for k, f in list(vars(o).items()):
                if isinstance(f, types.FunctionType) and f.__module__ == mod.__name__ and not f.__code__.co_freevars:
                    f.__code__ = blocked.__code__
                    names.append(f"{mod.__name__.rsplit('.', 1)[1]}.{k}")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", choices=sorted(PHOTO), required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("CONDA_PREFIX", sys.prefix)
    sys.path[:0] = [f"{SRC}/notebook", SRC]
    import inference as api  # official notebook/inference.py
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from hydra.utils import instantiate
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils
    blocked = block_nc_code()

    cfg_path = glob.glob(f"{os.environ['HF_HOME']}/hub/models--facebook--sam-3d-objects/snapshots/*/checkpoints/pipeline.yaml")[0]
    cfg = OmegaConf.load(cfg_path)  # the same steps as api.Inference.__init__
    cfg.rendering_engine, cfg.compile_model, cfg.workspace_dir = "pytorch3d", False, os.path.dirname(cfg_path)
    for k in ("slat_decoder_gs", "slat_decoder_gs_4"):
        cfg[f"{k}_config_path"] = cfg[f"{k}_ckpt_path"] = None
    api.check_hydra_safety(cfg, api.WHITELIST_FILTERS, api.BLACKLIST_FILTERS)
    pipe = instantiate(cfg)

    def mesh_only(outputs, with_mesh_postprocess, with_texture_baking, use_vertex_color):
        outputs["glb"] = postprocessing_utils.to_glb(None, outputs["mesh"][0], verbose=False, with_mesh_postprocess=False,
                                                     with_texture_baking=False, use_vertex_color=True, rendering_engine="pytorch3d")
        return outputs
    pipe.postprocess_slat_output = mesh_only
    torch.cuda.synchronize()
    t_load = time.time() - T0

    photo = np.array(Image.open(f"{a.photos}/{PHOTO[a.garment]}.png").convert("RGB"))
    cut = f"{a.inputs}/cutouts/{a.garment}_front"
    mask = np.array(Image.open(cut + "_mask.png").convert("L")) > 127
    delit = np.array(Image.open(cut + "_delit_rgba.png").convert("RGBA"))
    assert photo.shape[:2] == mask.shape == delit.shape[:2], (photo.shape, mask.shape, delit.shape)
    image = np.where((mask & (delit[..., 3] > 0))[..., None], delit[..., :3], photo).astype(np.uint8)
    rgba = np.dstack([image, mask.astype(np.uint8) * 255])

    def run():
        torch.cuda.synchronize()
        t = time.time()
        r = pipe.run(rgba, None, a.seed, stage1_only=False, with_mesh_postprocess=False, with_texture_baking=False,
                     with_layout_postprocess=False, use_vertex_color=True, stage1_inference_steps=None, decode_formats=["mesh"])
        torch.cuda.synchronize()
        return r, time.time() - t
    out, first = run()
    cold = time.time() - T0
    torch.cuda.reset_peak_memory_stats()
    warm = []
    for _ in range(2):
        out, t = run()
        warm.append(t)

    m = out["mesh"][0]
    v, f = m.vertices.float().cpu().numpy(), m.faces.cpu().numpy()  # Z up
    c = m.vertex_attrs[:, :3].float().cpu().numpy().clip(0, 1)
    np.savez_compressed(f"{a.out}/{a.garment}_raw.npz", v=v, f=f, c=c)
    out["glb"].export(f"{a.out}/{a.garment}_raw_vertex_colour.glb")
    info = {"garment": a.garment, "seed": a.seed, "raw_poly_count": len(f), "raw_vertices": len(v), "size_units": np.ptp(v, 0).tolist(),
            "load_sec": round(t_load, 2), "first_inference_sec": round(first, 2), "cold_start_sec": round(cold, 2),
            "warm_runs_sec": [round(x, 2) for x in warm], "warm_infer_sec": round(float(np.mean(warm)), 2),
            "torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3), "dtype": str(cfg.dtype),
            "steps": {"sparse_structure": pipe.ss_inference_steps, "slat": pipe.slat_inference_steps},
            "depth_model": cfg.depth_model.model.pretrained_model_name_or_path, "image_px": list(rgba.shape[:2]),
            "gaussian_decoders_loaded": False, "nc_functions_blocked": blocked, "nc_functions_executed": 0,
            "nvdiffrast_imported": "nvdiffrast" in sys.modules, "torch": torch.__version__, "attention": os.environ.get("ATTN_BACKEND"),
            "modules_loaded": sorted({k.split(".")[0] for k in sys.modules if not k.startswith("_")})}
    with open(f"{a.out}/{a.garment}_infer.json", "w") as fh:
        json.dump(info, fh, indent=1)
    with open(os.environ["GARMENT_STATS_JSON"], "w") as fh:
        json.dump({k: x for k, x in info.items() if k not in ("nc_functions_blocked", "modules_loaded")}, fh)
    print(json.dumps({k: x for k, x in info.items() if k != "modules_loaded"}))


if __name__ == "__main__":
    main()
