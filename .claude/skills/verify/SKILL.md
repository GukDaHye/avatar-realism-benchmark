---
name: verify
description: Measure and render a fitted garment (.blend + web .glb) on the fixed GNM mannequins, base and max body, on the H200. Use for every Gate 1 and Gate 2 garment candidate, and whenever asked to run /verify. Produces metrics.json, contact_sheet.png and individual renders; never a PASS/FAIL verdict. Also covers the older avatar mode (head / full body).
---

# /verify — garment mode

```bash
python3 scripts/garment/verify_garment.py --garment <fitted.blend> --web-glb <web.glb> \
  --slot top|outer|skirt|bottom --name <garment> --track <A|B|C|D> --out outputs/<name> \
  [--fabric wool_blazer|tweed_skirt|cotton_shirt] [--extra-metrics <json>]
```

About 1 minute. Metrics run on the CPU next to the render, which holds `/tmp/gpu_garment.lock`.
Quick look: `--only fabric_closeup --samples 64` (marks `partial_render: true`; not gate evidence).

Exit code 0 means the artifacts exist. **Do not declare a gate PASS.** Report numbers and paths; the Orchestrator scores.

## First time on the H200
```bash
scripts/garment/sync_h200.sh bootstrap     # isolated env, preflight baseline; idempotent, keeps the user's HF_TOKEN in .env
scripts/garment/sync_h200.sh push
ssh -o BatchMode=yes higgs@172.30.1.212 'cd /home/higgs/garment-bench/repo; set -a; . ../.env; set +a
  render-python scripts/garment/remote/build_mannequin_presets.py; render-python tests/test_garment_metrics.py'
```
The very first render compiles the CUDA kernel for about 3 minutes; later ones start at once.

## What the garment must provide
- `.blend`: metres, +Z up, facing -Y, worn on `gnm_mannequin_base`, textures packed. Every mesh is garment unless it is named `gnm_mannequin*` or has a `body_preset` property. Modifiers are evaluated.
- Shape key **`max_weight_shoulder`** (value 1 = worn on the max body), in the `.blend` and as a morph target in the web `.glb`. Without it the undeformed garment is measured on the max body and `max_shape_key_found` is `false`.
- Principled BSDF with Base Color texture, Normal, Roughness and Sheen Weight on every material.
- `--extra-metrics`: `peak_vram_gb`, `cold_start_sec`, `warm_infer_sec` (from `vram_monitor_h200.py`), `raw_poly_count`, `licenses: [{name, license, notes}]`, `body_mask: {vertex_indices: [...]}` (GNM vertex indices hidden under the garment), `closeup_xz: [x, z]`.
- Conversion jobs put input photos and crops only in `/home/higgs/garment-bench/tmp/inputs`; `temp_input_residuals` counts what is left there.

## Reading metrics.json
- `clipping_pct_base` / `_max`: unmasked body vertices with garment surface *inside* the body beneath them, as a share of the coverage band (body vertices with garment within 150 mm outside, plus the penetrating ones). The worse of `.blend` and web `.glb`. See `clipping_detail` for counts, depth, joints and `clipping_pct_without_mask`: a large mask can hide clipping, so read both.
- The metric samples body vertices (several mm apart). Cloth cutting through between two vertices is only visible in the renders.
- `peak_vram_gb` is the conversion job's value; `peak_vram_source` says `verify render only` when none was given. Render memory is in `vram_render`. GB = MiB / 1024.
- `roughness_median`, `sheen_weight`, `metallic_max`: sampled on the surface through the node tree, area weighted. `null` means the node setup could not be evaluated (see `pbr_detail.notes`).
- `side_seam_delta_e`: CIEDE2000 between front and back base colour along the left and right side seams (3–25 mm either side of the X-extreme, mean over 30 mm height bins, worse side; no lighting). Sleeves are excluded. Large patterns such as houndstooth raise it even without a seam: compare with `whole_strip` in `side_seam_detail`. `null` when Base Color is not a plain image or constant (bake it) or a side has fewer than 3 bins.
- `isolation_clean`: no forbidden cache, no new entry in the home directory, unchanged dotfiles, no own files in `/tmp` or `/var/tmp` compared with `outputs/preflight_baseline.json`. Paths in `isolation_detail`.
- `license_flags`: `NC`, `Korea-excluded`, `license-missing`. Empty with `licenses_declared: false` means nothing was declared, not that it is clean.

## Fixed setup
Blender 5.2.6 Cycles CUDA, ACES 2.0 at +0.75 EV, neutral 5600K HDRI, FOV 40°, `#6e6e6e` background, no denoise.
Views: `full_front`, `full_left45` (-45°), `full_right45` (+45°), `full_side` (+90°, subject's left), `full_back`, `fabric_closeup`, `max_body_front`, `max_body_side`. The camera is fixed to the mannequin, not to the garment.

# Avatar mode (previous benchmark, RTX 5080)
`python3 scripts/verify.py --input <asset> --mode head|full --out <dir>`. It measures skin, neck seam and pose against `specs/skin_spec.json` on the old server. Full notes: `git show v1-avatar-realism-benchmark:.claude/skills/verify/SKILL.md`.
