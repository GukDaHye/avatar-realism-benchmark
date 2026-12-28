#!/usr/bin/env python3
"""Merge stage reports: `stages` writes stage_metrics.json and completes gnm_head_params.json;
`compare` writes selfie_vs_render.png. .venv-ai, CPU only."""
import json
import sys

from PIL import Image, ImageDraw


def load(p):
    with open(p) as f:
        return json.load(f)


def stages(d):
    fit, params = load(f"{d}/vram_fit.json"), load(f"{d}/gnm_head_params.json")
    seg, light, layers = load(f"{d}/vram_segment.json"), load(f"{d}/delight_report.json"), load(f"{d}/layers_report.json")
    keys = ("peak_vram_gb", "own_process_peak_mib", "foreign_process_peak_mib", "baseline_vram_mib", "post_exit_vram_mib",
            "residual_vram_delta_mib", "residual_excluding_foreign_mib", "wall_time_sec", "gpu_lock_held")
    vram = {n: {k: v.get(k) for k in keys} for n, v in (("fit", fit), ("segment", seg))}
    params["vram_and_runtime"] = vram["fit"]
    params["vram_note"] = "whole-GPU peak includes other users' jobs; own_process_peak_mib is this stage (JAX ran on CPU)"
    with open(f"{d}/gnm_head_params.json", "w") as f:
        json.dump(params, f, indent=1)
    out = {
        "peak_vram_gb": max(fit["peak_vram_gb"], seg["peak_vram_gb"]),
        "inference_time_sec": round(fit["wall_time_sec"] + seg["wall_time_sec"], 1),
        "residual_excluding_foreign_mib": max(v["residual_excluding_foreign_mib"] for v in (fit, seg)),
        "gpu_stages": vram,
        "cpu_stages_sec": {"build_skin_textures": light["runtime_sec"], "author_skin_layers": round(layers["runtime_sec"], 1)},
        "landmark_rmse_px": params["landmark_rmse_px"], "landmark_median_error_px": params["landmark_median_error_px"],
        "landmark_p95_error_px": params["landmark_p95_error_px"], "landmark_image_size": params["image_size"],
        "cheek_L_balance": {k: light[k] for k in light if "cheek" in k},
        "albedo_face_mean_lab": light["albedo_face_mean_lab"], "photo_face_mean_lab": light["photo_face_mean_lab"],
        "mole": {k: light[k] for k in light if k.startswith("mole")} | {k: round(layers[k], 2) for k in
                 ("mole_L_bare", "mole_L_composite", "surround_L_composite")},
        "layers": layers}
    with open(f"{d}/stage_metrics.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("peak_vram_gb", "inference_time_sec", "landmark_rmse_px", "cheek_L_balance")}))


def compare(selfie, render, out, h=1572):
    ims = [Image.open(p).convert("RGB") for p in (selfie, render)]
    # Same face scale is not forced: the selfie is shown whole next to the fixed close-up framing.
    ims = [im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    sheet = Image.new("RGB", (sum(i.width for i in ims) + 20, h + 50), (32, 32, 32))
    x = 0
    for im, label in zip(ims, ("test_selfie.png (input)", "Gate 1 render: face_closeup front")):
        sheet.paste(im, (x, 50))
        ImageDraw.Draw(sheet).text((x + 12, 10), label, fill=(240, 240, 240), font_size=26)
        x += im.width + 20
    sheet.save(out)


if __name__ == "__main__":
    {"stages": stages, "compare": compare}[sys.argv[1]](*sys.argv[2:])
