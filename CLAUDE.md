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
  - DO NOT delete `/home/higgs/garment-bench`, `/tmp/gpu_garment.lock`, or the `garment-bench-temp` SSH key after Mode 1 or Mode 2 finishes!
  - Execute remote cleanup ONLY at the very end of Phase 3 AFTER Mode 1, Mode 2, **Phase 2.5 (Overfit Air-Gap & Dynamic RWT vs NVIDIA Warp XPBD)**, the combined comparison report, and local integrity verification have ALL completed!
- **Phase 2.5 — Overfit Non-Sticking Ease & Dynamic Motion Comparison (Top 1–2 Tracks Only):**
  - Scope: Run ONLY on the **top 1–2 highest-scoring tracks** from Phase 2 (all 3 garments: blazer, tweed skirt, wrinkled shirt) to avoid combinatorial explosion.
  - **Non-Sticking Ease Rule:** Do NOT shrinkwrap loose garments onto skin! Anchor ONLY shoulder line, collar/neck ring, and waistband to GNM Body (3–5 mm offset); preserve chest/torso/sleeve/skirt-hem ease volume and let gravity drape naturally.
  - **2 Dynamic Approaches Compared:**
    1. **Method 1 (`RWT + SpringBone` — Realtime 60fps Web):** `sentfromspacevr/robust-weight-transfer` (MIT) loose-fit weight transfer + inertial auxiliary SpringBones at skirt hem, jacket hem/tails, and cuffs for Three.js/R3F 60fps skinning.
    2. **Method 2 (`NVIDIA Warp GPU XPBD` — High-Realism Physics):** `warp-lang` (Apache 2.0) GPU XPBD cloth simulation against GNM Body colliders with fabric-specific tensile/bending stiffness (wool / tweed / cotton) for natural overfit drape, folds, and secondary flow.
  - **Dynamic `/verify`:** Capture keyframe contact sheet across **24 frames of dynamic motion (arm raise 45° + walk in place)** evaluating non-sticking air gap, dynamic clipping (`< 0.3%`), drape/flow realism, H200 simulation runtime, and Three.js/R3F frame budget.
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
- **[Phase 2 Track A — cuBVH is not MIT]** Root cause: CuMesh and its submodule `third_party/cubvh` both show an MIT licence, but `cubvh/LICENSE_NVIDIA` (instant-ngp) allows research and evaluation only, and official `to_glb` always uses it. Prevention: check every submodule for a second licence file; `run_trellis2.py` replaces `cumesh.bvh` and `o_voxel.postprocess`, so neither cuBVH nor `nvdiffrast` is loaded, and `uv_bake.py` handles export.
- **[Phase 2 Track A — RMBG-2.0 loads by itself]** Root cause: `Trellis2ImageTo3DPipeline.from_pretrained` builds the background remover even with `preprocess_image=False`. Prevention: replace `rembg.BiRefNet` before loading.
- **[Phase 2 Track A — CUDA headers of conda-forge]** Root cause: they live in `targets/x86_64-linux/include`; `nvcc` finds them, plain `g++` does not (`cuda.h: No such file`). Prevention: set `CPATH` and `LIBRARY_PATH` in `setup_env.sh`.
- **[Phase 2 Track A — First FlexGEMM run]** Root cause: FlexGEMM tunes its GEMM kernels once per GPU (`home/.flex_gemm/autotune_cache.json`), taking 38.6 s instead of 11.9 s. Prevention: never report timings from the autotune creation run.
- **[Phase 2 Track A — Raw O-Voxel mesh is not a wearable sheet]** Root cause: 4–34M faces in stacked non-manifold layers and missing cloth where sleeves touch torso. Prevention: `solid_sheet` in `uv_bake.py` fills front-to-back depth maps and opens only neck/front/hem/vent/cuffs; `separate_sleeves` swings hanging sleeves away first.
- **[Phase 2 Track A — Torn texture in web GLB]** Root cause: CuMesh/xatlas gave 1,200–4,900 tiny UV charts on wrinkled cloth; decimation to 25k tris tears seams. Prevention: cut 4–8 large front/back/side charts with conformal LSCM on a smoothed copy; always inspect the web GLB.
- **[Phase 2 Track A — Native colors & skirt orientation]** TRELLIS.2 returned the skirt rotated 180° and darker by ΔE76 5–18. Prevention: `facing_scores` checks orientation and `match_colour` applies one global Lab shift (reporting native difference).
- **[Phase 2 Track B — Official image+text prompt drops text]** Root cause: `garment-gen` `InferenceDataset` never reads `description` for `text_image` requests (sends literal `"None"`). Prevention: inject caption text directly into prompt templates and assert prompt change.
- **[Phase 2 Track B — PatternMaker image-only failure on tops]** Root cause: trained on full outfits on bodies; image-only yielded 0/18 usable blazer/shirt patterns, and predicted tops were waist-cropped (~50 cm) with 45° sleeves. Prevention: use body-scale framing + training-caption vocabulary hints + multi-seed selection + documented length grading (`prepare_top.py`).
- **[Phase 2 Track B — Hidden CGAL GPL-3.0 in CPU stage]** Root cause: `pygarment` calls `CGAL` (GPL-3.0) between PatternMaker and GarmentSewer; auditing only GPU stages missed it. Prevention: audit full single-process module lists across CPU+GPU stages.
- **[Phase 2 Track C — Template path & sharp edges]** Root cause: scan-mesh `drop_inner_wall` deletes folded lapels; smoothing pulls free V-edges inward; interpolated seam lookups leave 3 µm armpit holes. Prevention: use `fit_garment.py --template`, smooth free edges only along themselves, read shared seams by exact index, and use dedicated coarse template grids for web GLB (<24.8k tris).
- **[Phase 2 Track C/D — Shared `tmp/inputs` race]** Root cause: `/verify` checks shared `tmp/inputs`, counting parallel tracks' live runs. Prevention: check `temp_input_residual_files` by track prefix and verify on an idle staging folder; never delete another track's live files.
- **[Phase 2 Track D — Non-commercial Inria code & flat solids]** Root cause: `sam-3d-objects` imports two Inria/GRAPHDECO non-commercial files at startup (`gaussian_render.py`, `general_utils.py`) and returns flat closed solids (~10% depth). Prevention: load mesh decoder only + stub Inria functions to raise; split flat sleeves/panels cleanly before `fit_garment.py` (`split_flat.py`).
- **[Phase 2.5 — RWT licence trap]** `sentfromspacevr/robust-weight-transfer` is **GPL-3.0**, NOT MIT! Prevention: read every repo's `LICENSE` file; replace with paper author's MIT `rin-23/RobustSkinWeightsTransferCode` + `libigl` (MPL-2.0) (verified within 0.07–0.36 mm p95).
- **[Phase 2.5 — XPBD substeps, seam welding & web clipping]** Root cause: 20×14 XPBD stretched cloth 17.6% like rubber; unwelded Track C panels separated 4.4 mm; coarse web triangles cut skin (3.4% peak). Prevention: use 64×24 XPBD substeps (3.5% strain), tie `seam_pairs`, widen pencil skirt hems for 22° stride, and run `clear_skin` on web GLB exports.
- **[Phase 2.5 — `/verify` on skinned GLBs]** Root cause: Blender glTF importer creates an `Icosphere` bone-shape helper mesh and opens at frame 1, causing false 8–9% clipping. Prevention: exclude `pose.bones[].custom_shape` meshes and evaluate at frame 0.
