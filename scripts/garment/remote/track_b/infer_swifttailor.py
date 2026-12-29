#!/usr/bin/env python3
"""SwiftTailor inference with the official modules, unmodified: photo -> sewing pattern (PatternMaker) -> sewn mesh (GarmentSewer).

  gpu_lock_h200.sh python vram_monitor_h200.py --out-json m.json -- python infer_swifttailor.py --out DIR --jobs jobs.json [--repeat 3]

jobs.json: [{"name", "garment", "view", "text": null|str, "seed": int}]. Bf16 PatternMaker and fp32 GarmentSewer, as released.
Sampling is the official one (do_sample, T 1.1, top_p 0.85, top_k 50), so every job has a fixed seed.
Both models stay in VRAM. --repeat measures the first job again with warm models.

Exploring many samples: the CPU meshing of a sampled pattern can hang, and the GPU lock is shared. So the stages also run apart:
  --stage patterns (GPU)  ->  mesh_cpu.py boxmesh  ->  --stage gim (GPU)  ->  mesh_cpu.py sew
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
import traceback

T0 = time.time()
GB = "/home/higgs/garment-bench"
WT = f"{GB}/worktrees/garment-track-b"
ROOT = f"{WT}/vendor/garment-gen"
CUT = f"{GB}/shared_inputs/gate1_garment/cutouts"
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1")]
import hygiene  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drop_panels  # noqa: E402

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
os.chdir(ROOT)
import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from swifttailor.config import GLOBAL_CONFIG  # noqa: E402
from swifttailor.data.datasets.utils import SHORT_QUESTION_WITH_TEXT_LIST  # noqa: E402
from swifttailor.garmentsewer import pipeline as gs  # noqa: E402
from swifttailor.garmentsewer.gim.boxmesh_prep import DEFAULT_RESOLUTION, prepare_companions  # noqa: E402
from swifttailor.garmentsewer.gim.conditioning import spec_to_gs_inputs  # noqa: E402
from swifttailor.garmentsewer.gim.remeshing import MAX_BUCKET, create_obj_from_gim  # noqa: E402
from swifttailor.garmentsewer.gim.unwarping import create_gim_from_ply_texture  # noqa: E402
from swifttailor.patternmaker import inference as pm  # noqa: E402

PROCESS_START = time.time() - float(open("/proc/uptime").read().split()[0]) + int(open("/proc/self/stat").read().rsplit(") ", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")


def sync():
    torch.cuda.synchronize()
    return time.time()


# Body-scale framing: where the garment sits on a standing person who fills the frame like in the official example (fractions of the frame).
PLACE = {"blazer": (0.17, 0.39), "shirt": (0.17, 0.40), "skirt": (0.38, 0.38)}  # top edge, garment height


WORN = {"blazer": (0.68, 1.335), "shirt": (0.70, 1.335), "skirt": (0.70, 1.065)}  # garment height (m), height of shoulder tips or waist above the floor


def main_part(m):
    import cv2
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == 1 + np.argmax(st[1:, 4])


def worn(garment, view, dst):
    """Cutout laid over the bare mannequin of this benchmark, sleeves turned about the shoulder tip to its 38 degree A-pose."""
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bake_panels as bp
    p = bp.Photo(garment, view, json.load(open(f"{bp.SHARED}/garment_meta.json")))
    body = cv2.imread(f"{WT}/outputs/track_b/mannequin_front.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    al = body[..., 3:]
    img = body[..., :3] * al + 1 - al
    ppm = 1024 / 1.9
    h, z = WORN[garment]
    k = h * ppm / p.H
    y_at = (p.ty if p.sleeved else p.y0)
    to = lambda R, c, shift=(0, 0): np.c_[k * R, np.array([512, 1024 - (z + 0.1) * ppm]) + shift + k * (np.array(c) - [p.axis, y_at]) - k * R @ np.array(c)]
    xx = np.arange(p.mask.shape[1])[None] - p.axis
    solid = p.mask & ~p.inner if p.sleeved else p.mask
    trunk = solid & (xx > -p.lim[:, :1]) & (xx < p.lim[:, 1:]) if p.sleeved else solid
    layers = []
    for j in range(2) if p.sleeved else []:
        s, tip = p.sleeves[j], np.array(p.m["shoulder_tips_px"][j], float)
        now = np.degrees(np.arctan2(abs(s["d"][0]), s["d"][1]))
        a = np.radians((38 - now) * (1 if j == 0 else -1))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        n = np.array([-s["d"][1], s["d"][0]]) / np.hypot(*s["d"])
        R = R @ (np.eye(2) + 0.35 * np.outer(n, n))  # a sleeve in the photo is folded and thinner than the arm of the mannequin
        layers.append((main_part(solid & ((xx < 0) if j == 0 else (xx > 0)) & ~trunk), to(R, tip, (15 if j == 0 else -15, 10))))  # moved onto the arm
    layers.append((main_part(trunk), to(np.eye(2), [p.axis, y_at])))
    for m, M in layers:
        m = cv2.warpAffine(m.astype(np.float32), M, (1024, 1024), flags=cv2.INTER_AREA)[..., None]
        img = img * (1 - m) + cv2.warpAffine(p.rgb, M, (1024, 1024), flags=cv2.INTER_AREA) * m
    cv2.imwrite(dst, np.round(np.clip(img, 0, 1) * 255).astype(np.uint8))


def on_white(src, dst, garment, frame):
    """The official loader drops alpha with convert('RGB'), so the cutout gets a white ground first.

    fill: garment fills a square frame. body: garment at the size and height it has on a person who fills the frame."""
    im = Image.open(src).convert("RGBA")
    im = im.crop(im.getchannel("A").getbbox())
    if frame == "fill":
        s = round(max(im.size) * 1.12)
        at = (s - im.width) // 2, (s - im.height) // 2
    else:
        top, h = PLACE[garment]
        s = round(im.height / h)
        at = (s - im.width) // 2, round(top * s)
    out = Image.new("RGB", (s, s), "white")
    out.paste(im, at, im)
    out.save(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--inputs-only", action="store_true", help="write the worn inputs to --out and stop (no GPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--stage", choices=["all", "patterns", "gim"], default="all")
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.inputs_only:
        for g in {j["garment"] for j in jobs}:
            worn(g, "front", f"{out}/{g}.png")
        return
    if a.stage == "gim":
        import yaml  # noqa: F401
        sewer, dtype = gs.load_model("weights/garmentsewer/dpt.pt", "configs/garmentsewer/dpt_v16.yaml", "cuda:0")
        for f in sorted(glob.glob(f"{out}/*/*_cond.npz")):
            z = np.load(f)
            np.savez_compressed(f.replace("_cond.npz", "_gim.npz"), gim=gs.predict_gim(sewer, dtype, "cuda:0", z["cond"], gs.max_panels()),
                                label=np.round(z["cond"] * gs.max_panels()).astype(np.int16), stitching=z["stitching"], occupancy=z["occupancy"])
            os.remove(f)
        return
    with hydra.initialize_config_dir(version_base=None, config_dir=f"{ROOT}/configs/patternmaker"):
        cfg = hydra.compose("e2e_inference")
    assert cfg.precision == "bf16"
    d = cfg.data_wrapper.dataset
    ds = pm.build_inference_dataset(text="x", image=None, garment_tokenizer=hydra.utils.instantiate(d.garment_tokenizer), panel_classification=d.panel_classification,
                                    image_size=d.image_size, max_num_patches=d.max_num_patches, conv_template=d.conv_template)
    for f in glob.glob(f"{GLOBAL_CONFIG.cache_dir}/st_inference_*.json"):
        os.remove(f)
    t = time.time()
    model, tok = pm.load_patternmaker(my_pretrained_path=cfg.my_pretrained_path, llm_pretrained_path=cfg.llm_pretrained_path, model_config=pm.extract_model_config(cfg),
                                      dataset=ds, torch_dtype=torch.bfloat16, device="cuda:0")
    t1 = sync()
    pm_gib = torch.cuda.memory_allocated() / 2**30
    sewer, dtype = gs.load_model(cfg.gs_checkpoint, cfg.gs_config, "cuda:0")
    t2 = sync()
    load = {"imports_sec": round(t - PROCESS_START, 2), "patternmaker_load_sec": round(t1 - t, 2), "garmentsewer_load_sec": round(t2 - t1, 2),
            "patternmaker_weights_gib": round(pm_gib, 3), "garmentsewer_weights_gib": round(torch.cuda.memory_allocated() / 2**30 - pm_gib, 3),
            "patternmaker_dtype": "bfloat16", "garmentsewer_dtype": str(dtype), "attn": getattr(model.config, "_attn_implementation", None)}

    def run(job, staging, dest):
        img = f"{staging}/{job['name']}.png"
        if job.get("frame") == "worn":
            worn(job["garment"], job["view"], img)
        else:
            on_white(f"{CUT}/{job['garment']}_{job['view']}_delit_rgba.png", img, job["garment"], job.get("frame", "fill"))
        random.seed(job["seed"]), np.random.seed(job["seed"]), torch.manual_seed(job["seed"])
        inp = {"image_path": img} | ({"description": job["text"]} if job["text"] else {})
        ds.datapoints_names[:] = [("text_image" if job["text"] else "image", inp)]
        # Upstream bug (59ff6cb): InferenceDataset never reads the description of a text_image request, so the prompt says "None".
        # The text goes into the question templates here; the vendor code stays as released.
        ds.text_image_question_list = [q.replace("{sent}", job["text"] or "") for q in SHORT_QUESTION_WITH_TEXT_LIST]
        probe_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        prompt = ds[0][6][0]  # "questions" field
        random.setstate(probe_state[0]), np.random.set_state(probe_state[1]), torch.set_rng_state(probe_state[2])
        assert not job["text"] or job["text"] in prompt, prompt
        r = dict(job, prompt=prompt)
        torch.cuda.reset_peak_memory_stats()
        s0 = sync()
        spec = pm.generate_specs(model=model, tokenizer=tok, dataset=ds, out_dir=dest, torch_dtype=torch.bfloat16, conv_type=cfg.conv_type)[0]
        s1 = sync()
        r["patternmaker_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        r["patternmaker_sec"] = round(s1 - s0, 3)
        if a.stage == "patterns":
            return r | {"status": "pattern"}
        torch.cuda.reset_peak_memory_stats()
        if job.get("drop"):
            r["removed_panels"] = drop_panels.drop(spec, job["drop"])
        prepare_companions(spec, str(GLOBAL_CONFIG.root / cfg.gc_root), str(GLOBAL_CONFIG.root / cfg.sim_config), resolution=DEFAULT_RESOLUTION, overwrite=True)
        g = spec_to_gs_inputs(spec)
        s2 = time.time()
        cond = g["condition"][:, :, 2] * g["occupancy"]
        gim = gs.predict_gim(sewer, dtype, "cuda:0", cond, gs.max_panels())
        s3 = sync()
        obj = f"{dest}/{job['name']}/{job['name']}.obj"
        np.savez_compressed(obj[:-4] + "_gim.npz", gim=gim.copy(), label=np.round(cond * gs.max_panels()).astype(np.int16), stitching=g["stitching"])
        _, f, _ = create_obj_from_gim(gim=gim, occupancy=g["occupancy"], stitching_map=g["stitching"], max_bucket=MAX_BUCKET, use_texture=True, saving_path=obj, spec_path=spec)
        s4 = time.time()
        # Not part of the timing: the flat pattern pieces (cm, placed around the body) in the same raster, for the photo projection.
        b = obj[:-4]
        flat = create_gim_from_ply_texture(b + "_boxmesh.obj", b + "_texture.png", b + "_sim_segmentation.txt", b + "_flat.npz", island_padding_percent=4, min_uv_size=512)
        np.savez_compressed(b + "_flat.npz", flat=(flat[:, :, :3] * 600 - 300).astype(np.float32))
        r.update(status="ok", triangles=len(f), garmentsewer_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                 patternmaker_sec=round(s1 - s0, 3), boxmesh_and_uv_sec=round(s2 - s1, 3), garmentsewer_dpt_sec=round(s3 - s2, 3),
                 remesh_and_stitch_sec=round(s4 - s3, 3), total_sec=round(s4 - s0, 3))
        return r

    rows, cold, warm = [], None, []
    with hygiene.staged_job("swifttailor") as staging:
        for i, job in enumerate(jobs):
            try:
                r = run(job, staging, out)
            except Exception as e:  # invalid sampled patterns are a result, not a crash
                traceback.print_exc()
                r = dict(job, status=f"{type(e).__name__}: {e}"[:300])
            if i == 0:
                cold = time.time() - PROCESS_START
            rows.append(r)
            print(json.dumps(r), flush=True)
        for _ in range(a.repeat):
            r = run(jobs[0], staging, staging)
            warm.append(r)
            shutil.rmtree(f"{staging}/{jobs[0]['name']}")
    res = {"load": load, "jobs": rows, "warm_repeats": warm, "temp_input_residuals": hygiene.residuals()}
    json.dump(res, open(f"{out}/inference.json", "w"), indent=1)
    json.dump(sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")}), open(f"{out}/loaded_modules.json", "w"))
    stats = {"cold_start_sec": round(cold, 2), "warm_infer_sec": round(float(np.median([w["total_sec"] for w in warm])), 3) if warm else None,
             "torch_peak_allocated_gib": max((r.get("patternmaker_peak_gib", 0) for r in rows), default=None), "load": load}
    if os.environ.get("GARMENT_STATS_JSON"):
        json.dump(stats, open(os.environ["GARMENT_STATS_JSON"], "w"))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
