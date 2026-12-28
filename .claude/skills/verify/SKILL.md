---
name: verify
description: Measure and render a head or full-body avatar asset (.blend/.glb) with the fixed benchmark cameras, lighting and metrics on the remote RTX 5080. Use for every gate candidate, and whenever asked to run /verify. Produces metrics.json, contact_sheet.png and individual renders; never a PASS/FAIL verdict.
---

# /verify

```bash
python3 scripts/verify.py --input <asset.blend|asset.glb> [--textures <dir>] \
  --mode head|full --out outputs/<name> [--extra-metrics <json>]
```

- `head`: `upper_body` and `face_closeup` at 4 angles, `lighting_rotation`, `detail_crop`.
- `full`: `full_body`, `upper_body`, `face_closeup` at 4 angles, `neck_closeup` ×2, `detail_crop`; plus neck gap and ΔE.
- Quick look: `--only face_closeup --samples 64`. This marks `partial_render: true`; do not submit it as gate evidence.
- The GPU is shared with other users. The render waits (30 min at most, `--wait-timeout-sec`) until GPU memory in use is below `--wait-below-mib` (4096).

Exit code 0 means the artifacts exist. **Do not declare a gate PASS.** Report the numbers and paths; the Orchestrator scores.

## What the asset must provide
- Metres, +Z up, facing -Y in Blender (glTF: +Y up, facing +Z), subject-left = +X.
- **Submit `.blend` for skin.** GLB cannot carry subsurface scattering and changes sheen on import.
- Put maps and masks in `--textures`, named as in `specs/skin_spec.json` (`bare_albedo.png`, `mole_mask.png`, ...). Images in the `.blend` are relinked by file name; anything not found is listed in `missing_images`.
- Material names decide the zone: `cornea`, `sclera`/`eye`, `iris`, `lip`, `scalp`, `skin`/`face`/`head`/`body`, `teeth`/`gum`/`tongue`.
- Name the micro-normal Normal Map (or Bump) node with `micro`: it is switched off for `full_body`, where textures are also reduced to 2K.
- For a `full` run, modifiers must not change the viewport vertex count (apply them, or use viewport level 0), otherwise neck ΔE is `null`.

## Reading the output
- Angles: `left45` (-45°) shows the subject's right cheek (mole side). `side` (+90°) is the left profile.
- `peak_vram_gb` and `residual_vram_delta_mib` are whole-GPU values, so other users' jobs count. `residual_excluding_foreign_mib` and `vram.own_process_peak_mib` isolate this run; `vram.foreign_processes` lists the others.
- `neck_seam_gap_mm`: 0 when head and body are one connected mesh, otherwise the largest distance between the two open neck rings. `null` with `neck.error` means the rings were not found.
- `neck_color_delta_e`: worst 15° sector, base colour without lighting. On a single mesh the seam is a material boundary, else the narrowest neck section (check `neck.seam_location`); set the real height with `--neck-z`.
- `spec_range_check`: a texture-driven scalar input is sampled at the mesh vertices of its material; `in_range` is true when its p1–p99 lies in the spec range (±0.002). `in_range: null` means it could not be evaluated. The iris has no spec zone and is not checked.
- `extra-metrics` may supply `peak_vram_gb`, `inference_time_sec`, `body_distortion_metrics`. The highest VRAM peak across stages is reported.
