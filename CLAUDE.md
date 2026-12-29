# garment-conversion-benchmark — Architecture & Operating Rules

> Prior benchmark archive: `avatar-realism-benchmark` is preserved at git tag `v1-avatar-realism-benchmark` (`reports/final_comparison.md`, `specs/skin_spec.json`). Its fixed Track A GNM mannequin (`GNM Head + GNM Body`, Apache 2.0, 37,105 verts) is staged at `assets/avatar/gnm_mannequin.{glb,blend}` + `gnm_mannequin_params.{json,npz}`.

## 1. Mission & Role Separation
- **Goal:** Benchmark single-image (Mode 1: Front-only) vs dual-image (Mode 2: Front + Back) 2D-to-3D photorealistic garment conversion & auto-fitting on the fixed GNM mannequin (`assets/avatar/gnm_mannequin.*`) at full H200 precision across:
  - **Track A:** `TRELLIS.2-4B` full PBR (both `1024³` and `1536³` resolutions; O-Voxel open surfaces; audit `nvdiffrast`-free extraction feasibility)
  - **Track B:** `SwiftTailor` (`Qualcomm-AI-research/garment-gen` PatternMaker + GarmentSewer 2D→3D sewn patterns + de-lighted photo UV projection & back completion + fabric PBR)
  - **Track C:** `GNM Standard Garment Templates` (silhouette length/width deformation on GNM Body base templates + de-lighted photo PBR projection)
  - **Track D (Optional Control):** `SAM 3D Objects` (`facebook/sam-3d-objects` — non-blocking; if gated/unavailable, log reason and `SKIP`)
- **Two-Mode Experimental Matrix (Mode 1 vs Mode 2):**
  - **Mode 1 (`front_only`):** Front photo only (`garment_top_blazer.png`, `garment_bottom_skirt.png`, `garment_wrinkled_photo.png`); back side inferred/synthesized.
  - **Mode 2 (`front_back`):** Front + Back photos (`*_back.png` all 3 staged in `assets/samples/`). First inspect whether each model natively supports multi-view (front+back) geometry conditioning; if single-image-only, do NOT hack fake APIs — run `SAM 2` back segmentation + De-lighting, refine back silhouette, and project/bake back-panel UV texture & PBR seamlessly across side seams (`side_seam_delta_e`).
- **Deferred Remote Cleanup Rule (CRITICAL):**
  - DO NOT delete `/home/higgs/garment-bench`, `/tmp/gpu_garment.lock`, or the `garment-bench-temp` SSH key after Mode 1 finishes!
  - Execute remote cleanup ONLY at the very end of Phase 3 AFTER BOTH Mode 1 AND Mode 2 experiments, the combined Mode 1 vs Mode 2 comparison report, and local integrity verification have ALL completed!
- **Role Separation (STRICT):**
  - **Orchestrator & Verifier (Neon):** Owns specs (`CLAUDE.md`, `specs/garment_contract.json`, `specs/eval_rubric.md`), dispatches Builder tasks, performs independent numerical & visual grading, runs dependency license audit, writes final report & executes verified cleanup.
  - **Builder (Claude Code):** Implements code, isolated H200 envs, portable Blender (`bpy`), rendering, and `/verify` captures. **NEVER self-certify Gate PASS.** Only report factual metrics, artifact paths, and observed issues.

## 2. Remote H200 Server Isolation & Zero-Residue Cleanup Rules (STRICT)
- **Target Host:** `ssh -o BatchMode=yes higgs@172.30.1.212`
  - Hardware: **NVIDIA H200 NVL (143,771 MiB / 141 GB VRAM)**, 157 GiB RAM, 1.8 TB free SSD, Ubuntu 24.04.5 LTS, Driver 580.196.07 / CUDA 13.0.
  - ALWAYS pass `-o BatchMode=yes` on EVERY `ssh`, `scp`, and `rsync` invocation so no password prompt can ever hang unattended runs.
- **NO `sudo` / NO `apt` / NO `apt-get` (ABSOLUTE PROHIBITION):**
  - Never invoke `sudo`, `apt`, or `apt-get` on `172.30.1.212`.
  - Install ALL needed user-space runtimes (micromamba/conda, uv, CUDA toolkit / `nvcc`, `cmake`, `ninja`, `git-lfs`, portable Blender tarball, EGL/OpenGL user-space libs like `libglvnd`/`libegl`/`libxi`/`libxrender`/`libxxf86vm`/`libsm`) strictly INSIDE `/home/higgs/garment-bench/`.
- **Single-Folder Containment (`/home/higgs/garment-bench` ONLY):**
  - ALL remote code, venvs (`/home/higgs/garment-bench/envs/`), portable tools (`/home/higgs/garment-bench/tools/`), caches (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `CONDA_PKGS_DIRS`, `XDG_CACHE_HOME`, `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `MPLCONFIGDIR`), and outputs MUST live strictly under `/home/higgs/garment-bench/`.
  - NEVER modify `~/.bashrc`, `~/.profile`, `~/.config`, or create `~/.cache/huggingface`! Inject all env vars via `/home/higgs/garment-bench/.env` and script headers only.
- **CUDA Extension Build Rules (Hopper H200):**
  - Always export `TORCH_CUDA_ARCH_LIST="9.0"` when building CUDA extensions (`flash-attn`, `spconv`, `cumesh`, `o-voxel`, `flexgemm`, `nvdiffrast`, etc.).
  - Keep each track in its own isolated env under `/home/higgs/garment-bench/envs/<track>` with matching PyTorch CUDA wheel & conda-forge `cuda-toolkit` versions.
- **Serial GPU Lock (`/tmp/gpu_garment.lock`):**
  - Acquire exclusive `flock -x /tmp/gpu_garment.lock` around GPU jobs when worktrees run in parallel so VRAM/timing measurements are uncontaminated.
- **Full-Precision & Commercial Downsizing Telemetry:**
  - Run official full precision (`bf16`/`fp16`) and full resolution (NO int8/4-bit quantization compromises!).
  - Measure and log separately: **Peak VRAM (GB)** (to evaluate 24GB / 48GB / 80GB commercial downsizing), **Cold Start Time (s)** (process boot + model load + first run), and **Warm Inference Time (s)** (model resident in VRAM).
- **Security — Zero Temp Image Retention:**
  - Immediately securely delete (`rm -f`) all uploaded/preprocessed temporary input images and intermediate crops upon completion OR failure of each conversion run, and assert `temp_input_residuals == 0` in `/verify`.

## 3. Hard License & Anti-Bypass Rules
- **NO paid external APIs** (no Meshy, Tripo, etc.).
- **NO Non-Commercial (NC) models** (strictly DO NOT use `briaai/RMBG-2.0` [CC BY-NC-4.0], `MoGe-2` [CC BY-NC-SA 4.0], etc. — use Apache-2.0 `SAM 2` for segmentation!).
- **NO Korea-excluded commercial licenses** (strictly DO NOT use Hunyuan3D 2.0/2.1 or any Tencent/other model restricting Korea commercial service!).
- **Sub-Dependency License Audit Mandatory:** Record exact license & commercial risk of EVERY package and checkpoint on the actual inference path (`SAM 2`, `TRELLIS.2`, `DINOv3`, `nvdiffrast`, `nvdiffrec`, `CuMesh`, `O-Voxel`, `SwiftTailor`, `InternVL3-2B`, `Qwen2`, `GarmentCode`, `SAM 3D Objects`, `GNM v4`) in `reports/license_audit.md`. Explicitly verify whether `TRELLIS.2` inference & mesh extraction can run WITHOUT `nvdiffrast`.

## 4. Fixed Inputs (Immutable)
- Mannequin: `assets/avatar/gnm_mannequin.{glb,blend}` + `assets/avatar/gnm_mannequin_params.{json,npz}` (GNM Body: 37,105 verts, 1m scale, glTF Y-up/+Z front → Blender +Z up/-Y front, canonical 38° A-Pose; supports `base` and `max_weight_shoulder` body presets via `gnm_body.npz`).
- Garment photos (Mode 1 Front + Mode 2 Back — all 6 staged & immutable):
  1. `assets/samples/garment_top_blazer.png` & `garment_top_blazer_back.png` (slot: `outer`, structured navy wool blazer on wooden hanger; back features center-back seam, princess seams, single center back vent)
  2. `assets/samples/garment_bottom_skirt.png` & `garment_bottom_skirt_back.png` (slot: `skirt`, flat-lay houndstooth tweed midi pencil skirt; back features center-back seam, concealed back zipper, waist darts, back kick vent/slit)
  3. `assets/samples/garment_wrinkled_photo.png` & `garment_wrinkled_photo_back.png` (slot: `top`, wrinkled sage cotton button-down shirt on hardwood floor; back features shoulder yoke, box pleat, natural wrinkles)

## 5. Verification Contract (`/verify`)
- Every Gate 1 and Gate 2 garment candidate MUST pass through `/verify` producing `metrics.json` + `contact_sheet.png` + individual renders:
  1. **Quantitative Checks:** `peak_vram_gb`, `cold_start_sec`, `warm_infer_sec`, `raw_poly_count`, `web_poly_count` (decimated target `<= 25,000` tris for 30fps web), `clipping_pct_base` (`< 0.3%`), `clipping_pct_max` (`< 0.3%`), `side_seam_delta_e` (front/back side-seam Lab ΔE2000 continuity), `temp_input_residuals` (`== 0`), `pbr_channels` (`base_color`, `normal`, `roughness`, `sheen`), `roughness_median` (anti-plastic matte fabric range `0.70–0.95`), `isolation_clean` (zero files created outside `/home/higgs/garment-bench` such as `~/.cache/huggingface`), `license_tags`.
  2. **Visual Checks (GNM Mannequin Wearing Garment):**
     - Neutral 5600K studio HDRI, **ACES Filmic / ACES 2.0** (+0.75 EV calibrated), **FOV 40°** (within 35–45°), Cycles GPU (no denoise or subtle clean SPP).
     - Views: **Full Body 5 Angles** (`front` 0°, `left45` -45°, `right45` +45°, `side` +90°, **mandatory `back` 180°**), **Lapel / Fabric Close-up** (checking weave normal, matte roughness, buttons/collar/open openings), and **Max Body Slider Comparison** (`base` vs `max_weight_shoulder` side-by-side to visually confirm zero clipping!).

## 6. Failure Recovery & Self-Update Rule
- **Max 3 attempts per Gate.** If the same defect persists for 2 consecutive attempts, STOP patching, discard the flawed module, redesign cleanly from root cause, and run Attempt 3.
- **Self-Update Rule (MANDATORY):** Whenever a build failure, clipping bug, gloss/plastic defect, CUDA/EGL issue, or dependency conflict is resolved, IMMEDIATELY append an entry to Section 7 below with Root Cause + Prevention Rule.

## 7. Lessons Learned & Regression Guards (`garment-conversion-benchmark`)
- **[Phase 0 Pre-flight — H200 Bare Runtime]** `higgs@172.30.1.212` (Ubuntu 24.04, H200 NVL 141GB, Driver 580.196.07) has `gcc`/`g++`/`git`/`python3` only — NO `conda`, `uv`, `nvcc`, `cmake`, `ninja`, `git-lfs`, or system `libEGL`/`libGL`. Prevention: bootstrap micromamba + `uv` + conda-forge `cuda-toolkit`/`cmake`/`ninja`/`git-lfs`/`libglvnd`/`mesa`/X11 libs + portable Blender tarball strictly inside `/home/higgs/garment-bench/tools` with zero `sudo`/`apt`.
- **[Phase 0 Pre-flight — TRELLIS.2 Gated & NC Dependencies]** `microsoft/TRELLIS.2-4B` (MIT) defaults to `briaai/RMBG-2.0` (CC BY-NC-4.0 — PROHIBITED!) and `facebook/dinov3-vitl16-pretrain-lvd1689m` (manual-gated on HF; no `HF_TOKEN` on H200). Prevention: disable `rembg_model` completely and feed Apache-2.0 `SAM 2` RGBA cutouts (`preprocess_image=False`); explicitly check `facebook/dinov3-vitl16-pretrain-lvd1689m` HTTP 200 before Track A inference and surface Hard Blocker #1 if unapproved.
- **[Phase 0 Pre-flight — SwiftTailor Weights & Deps]** `Qualcomm-AI-research/garment-gen` (`BSD-3-Clause-Clear`) + `GarmentCode` (`MIT`) host ~8.6 GB weights publicly on GitHub Releases (`v1.0.0`) + ungated `OpenGVLab/InternVL3-2B-Instruct` tokenizer (`MIT`), and NVIDIA Warp is optional (GarmentSewer DPT→GIM produces sewn meshes directly).
- **[Phase 0 — `.env` holds the user's token]** `/home/higgs/garment-bench/.env` already contained `HF_TOKEN` before the bootstrap. Prevention: `bootstrap_h200.sh` only replaces its own marked block and keeps mode 600; never overwrite, print, rsync or log this file.
- **[Phase 0 — Hidden home writes]** Root cause: conda (`~/.conda`), Blender (`~/.config/blender`), CUDA (`~/.nv`) and OptiX ignore the usual cache variables. Prevention: `.env` also redirects `HOME` to `/home/higgs/garment-bench/home` and sets `CUDA_CACHE_PATH`, `OPTIX_CACHE_PATH`, `BLENDER_USER_RESOURCES`. Source `.env` in every remote command; `isolation_clean` compares the real home, `/tmp` and `/var/tmp` with `outputs/preflight_baseline.json`. `~/.nv/ComputeCache` (empty) existed before us.
- **[Phase 0 — No OptiX on this server]** Root cause: the driver install has no `libnvoptix.so.1` (OptiX error 7804). Prevention: use Cycles CUDA; the OptiX and HIPEW warnings at start-up are harmless. Installing the library needs `sudo`, so do not try.
- **[Phase 0 — First CUDA render takes ~190 s]** Root cause (inferred from the one-off delay): Blender 5.2.6 has no prebuilt kernel for Hopper (sm_90) and the driver compiles it once. It is then cached in `cache/nv`. Prevention: keep `CUDA_CACHE_PATH`; never report the first render after a cache wipe as render speed.
- **[Phase 0 — conda-forge X11 names]** Root cause: X11 libraries are `xorg-libxi`, `xorg-libxrender`, ... there, not `libxi`. Prevention: see `RENDER_PKGS` in `bootstrap_h200.sh`. `render-python` sets `LD_LIBRARY_PATH` for bpy only, so system tools keep their own libraries. Import `bpy` before `bmesh` or `mathutils`.
- **[Phase 0 — Max body preset]** The contract is not self-consistent: +18 % volume is a radial scale of 1.086, not 1.12 / 1.10. The preset follows the volume and the +10 % shoulder joint width, solved on GNM sliders, so `body_000` ends at +0.60 instead of +2.2 sigma. The measured waist is at Z 105.0 cm and the widest hip at 76.0 cm (contract: ~102 / ~84); `mannequin_landmarks.json` has rings at both heights.
- **[Phase 0 — Clipping test garment]** Root cause: a plain 6 mm offset of the max body really enters the opposite skin in the crotch crease (0.03 mm), so a "0.0 %" test failed there. Prevention: build zero-clipping test garments above Z 0.80 m; do not loosen the metric.
- **[Phase 0 — Dark patches at the hem]** Root cause: smooth shading across the 90 degree rim of a Solidify modifier. Prevention: add an Edge Split (50 degrees) after Solidify, or mark rim edges sharp.
- **[Phase 0 — Grey iris in the mannequin GLB]** Root cause: a white, partly transparent cornea shell. Prevention: black base colour with alpha 0.05. The GLB has no subsurface scattering; judge skin on the `.blend`.
- **[Phase 1 — Hanger colour rule]** Root cause: a "warm = wood" rule over the whole photo also removed brown buttons, and a "dark = shadow" rule bit the collar. Prevention: colour rules act only where the prop can be (hanger: top 14 % of the height; shadow: 35–85 %). Look at collar, buttons and cuffs in `preprocess_sheet.png` after every rule change.
- **[Phase 1 — Axis search]** Root cause: a flat-laid photo is wider than the 3D garment, so a plain silhouette score picked a wrong rotation. Prevention: compare width-normalised silhouettes and penalise the width ratio separately. Skirts and closed collars give no front/back cue; check them by eye.
- **[Phase 1 — Film across a lapel V]** Root cause: near its tip the film is parallel to the chest, so geometry cannot tell it from cloth. Prevention: the photo's `*_inner.png` mask decides what is opening.
- **[Phase 1 — Hole filling hangs]** Root cause: bmesh hole fill plus subdivide/beautify ran more than 600 s on scan-like rims. Prevention: `fill_loops` (constrained Delaunay + soap film) in `mesh_ops.py`.
- **[Phase 1 — Sleeves fused to the torso]** Root cause: cutting them apart leaves both sides open, and leaving them gives bat wings. Prevention: cut along the crease line and close both sides with a faired patch before mapping.
- **[Phase 1 — Flared hem]** Root cause: a hem is never level, so the outermost height sections hold only part of the ring, look narrow and off-centre, and get stretched sideways. Prevention: `map_torso` holds the first whole ring (all 16 sectors present), 4 cm past the smoothing.
- **[Phase 1 — Rim trim depth]** Root cause: trimming 12 mm reaches across a folded hem and slits the cloth into extra rims. Prevention: keep 8 mm then 4 mm, and compare `rims_after_fit` with the contract's open boundaries.
- **[Phase 1 — Black holes through the V]** Root cause: body-mask skin was hidden too close to open edges. Prevention: the mask stays 70 mm away from every open edge.
- **[Phase 1 — Navy turns grey]** Root cause: white sheen on dark cloth. Prevention: sheen tint from the yarn colour (`fabric.py`).
- **[Phase 2 Track D — SAM 3D Objects env]** Root cause: CUDA extensions miss `cuda_runtime_api.h`, Open3D and the GUI OpenCV need `libGL.so.1`, and the hydra patch URL of the README is 404. Prevention: `setup_track_d_env.sh` exports `CPATH`/`LIBRARY_PATH` to `targets/x86_64-linux`, installs headless OpenCV + conda-forge libGL, and uses stock hydra 1.3.2 (inference works without the patch). Use a private `CONDA_PKGS_DIRS` per track: a shared one blocks on another track's lock.
- **[Phase 2 Track D — Non-commercial code inside a commercial licence]** Root cause: the repository vendors two Inria/GRAPHDECO files (`gaussian_render.py`, `gaussian/general_utils.py`) that are imported at start-up. Prevention: load the mesh decoder only and replace their functions with stubs that raise. `pipeline.yaml` loads MoGe v1 (MIT), not MoGe-2 (NC); check this again after every update.
- **[Phase 2 Track D — `gpu_lock_h200.sh` resets PATH]** Root cause: it sources `.env` again. Prevention: use absolute interpreter paths and set variables inside the locked script. Do not wait with `pgrep -f <pattern>` over ssh: it matches its own command line and never ends.
- **[Phase 2 Track D — Flat-lay solids]** Root cause: SAM 3D Objects returns a flat garment as a closed solid, about 10 % deep, with inner walls. `fit_garment.py` then crashes or leaves skin outside the cloth. Prevention: `bake_track_d.py` keeps the outer skin, `split_flat.py` cuts the sleeves off while the mesh is flat, then torso and sleeves are opened to half ellipses.
- **[Phase 2 Track D — Shards after push-out]** Root cause: `push_out` diverges on long triangles and on cloth inside an arm. Sources were one-triangle-wide strips stretched by the opening, sleeve folds that reach the other wall, and the engine's own decimation above 120,000 faces, which merges flat strips. Prevention: split edges > 1.5 % of the height, open the sleeves too, fair the cut, and hand over < 120,000 faces.
- **[Phase 2 Track D — Two sides of a cut on the same points]** Root cause: the vertex weld joins them again, and a label lookup by position picks a random side. Prevention: leave a small gap, and carry labels by vertex index.
- **[Phase 2 Track D — Outer-skin test with random rays]** Root cause: with 40 random directions some normals have no ray in the narrow cone, so good cloth is dropped. Prevention: evenly spread directions (Fibonacci sphere).
- **[Phase 2 Track D — Small holes that come back]** Root cause: a filled tear can repeat an existing face or leave a flap (one open edge, one edge shared by three faces). The engine's cleaning drops these faces and the rim trim widens the hole to 1–3 cm. Prevention: `split_flat.py` removes repeated and flap faces first and then closes pinholes with fans; compare `rims_after_fit` with the number of contract openings (coat and shirt 4, skirt 2). 0.0 % clipping does not show holes: look at the contact sheet.
- **[Phase 2 Track D — Hard side seam in Mode 2]** Root cause: blending by the normals of the flat mesh puts the change on a steep side wall, and outline pixels are drawn out into streaks (ΔE 12–14). Prevention: blend by the smoothed normals of the opened mesh, unroll the wall depth into the photo x, and fade the tone offset up to the middle of the back.
- **[Phase 2 — `temp_input_residuals` counts all tracks]** Root cause: `/verify` reads the shared `tmp/inputs`, so a parallel track's active run is counted. Prevention: read `temp_input_residual_files` (the folder name has the track) and measure again when the folder is empty; never delete another track's files.
