# avatar-realism-benchmark — Architecture & Operating Rules

## 1. Mission & Role Separation
- **Goal:** Build and benchmark a hairless (bald) photorealistic GNM Head pipeline compliant with `specs/skin_spec.json`, then mount that exact verified head onto:
  - **Track A:** `GNM Head` + `GNM Body` (standard body + parametric slider fitting)
  - **Track B:** `GNM Head` + `SAM 3D Body → MHR` (`test_body_fitted.png` & `test_body_loose.png` → A-Pose normalization + neck stitching)
- **Role Separation (STRICT):**
  - **Orchestrator & Verifier (Neon):** Owns specs, dispatches Builder tasks, runs independent scoring against `specs/eval_rubric.md`, writes final report.
  - **Builder (Claude Code):** Implements code, Blender (`bpy`), rendering, remote GPU execution, and `/verify` captures. **NEVER self-certify Gate PASS.** Only report factual outputs, metrics, and artifact paths.

## 2. Environment & Remote GPU Server
- **Local Workspace (Mac):** `/Users/dahye/orca/projects/avatar-realism-benchmark`
- **Remote GPU Server:** `higgs-ai@192.168.0.52` (Linux, **NVIDIA GeForce RTX 5080 16GB VRAM**, 748GB free NVMe)
- **Remote Project Mirror:** `/home/higgs-ai/projects/avatar-realism-benchmark` (sync via `rsync`; never touch `~/project/3d_poc`)
- **Shared Model Cache (read-only reuse):**
  - `HF_HOME=/home/higgs-ai/ai-model/hf_cache`
  - Cached models already available: `google/gnm-v4` (`gnm_head.npz`, `gnm_body.npz`), `google/glr-v4`, `google/gmr-v4`
  - GNM source reference: `https://github.com/google/GNM` (also cloned at `/home/higgs-ai/project/3d_poc/vendor/GNM` for read-only reference)
  - Headless Blender Python (`bpy 5.2.6 LTS` with Cycles OPTIX/CUDA on RTX 5080): `/home/higgs-ai/project/3d_poc/.venv-blender/bin/python` (or project-local venv with `bpy`)
  - `uv` binary: `/home/higgs-ai/.local/bin/uv`

## 3. Hard GPU & VRAM Safety Rules
1. **Peak VRAM < 15.0 GB (15,360 MiB) STRICT:**
   - Every AI inference or Cycles GPU render stage MUST run in its own isolated virtual environment and dedicated subprocess so 100% of VRAM is released upon process exit.
   - Measure peak GPU VRAM during every GPU subprocess (e.g., `nvidia-smi` polling at 200ms + `torch.cuda.max_memory_allocated()`) and log to JSON.
2. **Mandatory Serial GPU Lock (`/tmp/gpu_bench.lock`):**
   - ALL remote GPU scripts (AI inference AND GPU Cycles rendering) MUST acquire an exclusive `flock` on `/tmp/gpu_bench.lock` via `scripts/gpu_lock.sh` before touching CUDA/OPTIX.
   - Even when Track A and Track B are developed in parallel Orca git worktrees, GPU execution MUST serialize through `/tmp/gpu_bench.lock`.
   - Never leave orphan GPU processes running.

## 4. Hard Prohibitions
- **NO paid external APIs** (no Meshy, Tripo API, etc.).
- **NO cartoon/stylized fallback models.** Photorealistic human anatomy & PBR skin only.
- **NO hair geometry or painted hair on scalp/forehead:** Hair is strictly excluded (bald / 민머리) so facial skin & cranial silhouette are evaluated cleanly.
- **NO modifying fixed inputs:** `assets/samples/test_selfie.png`, `assets/samples/test_body_fitted.png`, `assets/samples/test_body_loose.png` are immutable.
- **NO baking directional photo shadows/highlights into albedo:** De-lighting is mandatory.
- **NO erasing the subject's right cheek mole** (viewer-left cheek in `test_selfie.png`).

## 5. Verification Contract (`/verify`)
- Skill path: `.claude/skills/verify/SKILL.md` + `scripts/verify.py`
- Every gate candidate MUST pass through `/verify`, producing:
  1. **Quantitative Metrics JSON (`metrics.json`):**
     - `peak_vram_gb` (< 15.0)
     - `inference_time_sec`
     - `poly_count`, `vertex_count`, `uv_coverage_pct`, `uv_out_of_bounds_pct`
     - `pbr_channels` (base_color, normal, roughness, sss/subsurface, clearcoat/cornea, sheen/fuzz, element masks)
     - `texture_resolutions` (full_body >= 2048, closeup >= 4096)
     - `neck_seam_gap_mm` (Track A/B), `neck_color_delta_e` (Track A/B), `body_distortion_metrics` (Track B fitted vs loose)
  2. **Visual Verification Contact Sheet (`contact_sheet.png`) + individual renders:**
     - **Phone 30cm 3 Framings:**
       - `full_body` (~1.5 px/mm, head height = 1/8 frame height) — 2K texture mode
       - `upper_body` (~3.9 px/mm, head-to-waist = frame height) — 4K texture mode
       - `face_closeup` (~7.9 px/mm, face width = 90% frame width) — 4K texture + micro-normal active
     - **4 Camera Angles per framing:** `front` (0°), `left45` (-45°), `right45` (+45°), `side` (+90°)
     - **Camera & Color Pipeline:** FOV 35–45° (default 40° portrait/telephoto to avoid wide-angle distortion), **ACES Filmic** (or Blender AgX/Filmic calibrated ACES Filmic view transform), **neutral studio HDRI** (even soft studio lighting, zero colored tint).
     - Head-only Gate 1 renders `face_closeup` (4 angles) + `upper_body` bust framing (4 angles) + `lighting_rotation` / `detail_crop` (right cheek mole + skin pore micro-texture crop).

## 6. Failure Recovery & Self-Update Rule
- **Max 3 attempts per Gate.**
- If the **same defect persists for 2 consecutive attempts**, STOP patching; discard the broken approach, redesign cleanly from root cause, and execute Attempt 3.
- **Self-Update Rule (MANDATORY):** Whenever a build failure, VRAM spike, dependency conflict, or visual defect is fixed, IMMEDIATELY append an entry to Section 7 (`Lessons Learned & Regression Guards`) below with Root Cause + Prevention Rule.

## 7. Lessons Learned & Regression Guards
- **[Phase 0 Init — Server Probe]** `higgs-ai@192.168.0.52` has RTX 5080 (16,303 MiB, Blackwell sm_120) with `torch 2.11.0+cu128` and `bpy 5.2.6 LTS` (Cycles OPTIX/CUDA working headless). Always export `HF_HOME=/home/higgs-ai/ai-model/hf_cache` so cached `google/gnm-v4`, `google/glr-v4`, and `google/gmr-v4` weights are reused without redownloading.
- **[Phase 0 Init — Gated Model Check]** `facebook/sam-3d-body-dinov3` and `facebook/sam-3d-body-vith` are manual-gated on Hugging Face (`403` until approved on account `goodDahye`). Never hardcode silent fallbacks; verify HF HTTP 200 before Track B inference and surface Hard Blocker #1 cleanly if 403.
- **[Phase 0 — Shared GPU]** Root cause: other users' jobs (e.g. `jenkins`, up to ~11.7 GB) run on the RTX 5080 and do not take `/tmp/gpu_bench.lock`, so whole-GPU peak/residual readings can include them. Prevention: launch GPU work only via `scripts/gpu_lock.sh` + `scripts/remote/vram_monitor.py --wait-below-mib`, and read `own_process_peak_mib`, `residual_excluding_foreign_mib` and `foreign_processes` next to the whole-GPU values. Never kill foreign processes.
- **[Phase 0 — Blender 5.2 color]** Root cause: the `view_transform` RNA enum lists only `NONE` headless, and `ACES` is not a valid name. Prevention: assign `ACES 2.0` directly (built in; `ACES 1.3` also exists) and catch `TypeError`. ACES 2.0 shows scene grey 0.18 at sRGB 89, so `/verify` fixes exposure at +0.75 EV (→ 117). Keep it identical for every asset.
- **[Phase 0 — GLB loses skin shading]** Root cause: glTF has no subsurface scattering, and Blender re-imports sheen as weight 1.0 × tint (chalky skin). Prevention: submit `.blend` to `/verify` for skin; use GLB for geometry only.
- **[Phase 0 — GLB vertex count]** Root cause: exporters split vertices at UV seams. Prevention: compare `vertex_count` (exact-position welded; 17,821 for GNM Head) with the rubric, not `vertex_count_raw`.
- **[Phase 0 — Albedo bake]** Root cause: Principled sheen/coat attenuate the baked diffuse colour (known ΔE 2.72 read as 2.40). Prevention: zero sheen and coat before baking base colour for ΔE.
- **[Phase 0 — 2K texture mode]** Prevention: `Image.scale()` alone is not relied on, because Cycles may re-read unpacked file images from disk at full size; scale a copy and `pack()` it.
- **[Phase 0 — GNM UV layout]** Eyes, teeth and tongue each use their own full 0–1 UV space overlapping the skin's. Prevention: give them separate materials/textures; never bake them into the skin atlas.
- **[Phase 1 — GNM fit camera]** Root cause: `posed_verts` are in OpenCV camera space (`world_to_camera` = identity, +z away from the camera), so front-facing normals have negative z. Prevention: derive facing from the view vector, never from the sign of z. The selfie carries no focal length; 53° long-edge FOV was among the lowest errors of a 35–65° sweep (3.58 px) and is an estimate.
- **[Phase 1 — GNM fit runs on CPU]** `.venv-gnm` has CPU-only JAX (own VRAM 0, ~75 s). Whole-GPU peaks logged for this stage are other users' jobs; read `own_process_peak_mib`.
- **[Phase 1 — Chroma blotches after de-lighting]** Root cause: the photo is 8-bit, so dividing out the lighting amplifies chroma noise, and in near-black creases it becomes an orange glow. Prevention: blur pixel-scale chroma, remove 1.5 mm-scale chroma outside brows, lids, lips and moles, and zero it in creases.
- **[Phase 1 — Nostril mask]** Root cause: a darkness threshold also catches the alar creases and paints dark stripes beside the nose. Prevention: define nostril interior by geometry (nose vertices no outside view can see).
- **[Phase 1 — Eyelid ring]** Root cause: the fitted eye opening is ~1 mm (inner corner up to 4 mm) smaller than in the photo, so sclera, glints and lashes project onto the lids. Prevention: refill the first millimetres around the eye from lid skin further out and paint the lash root on the upper margin. The dark line ~3 mm above the margin is the subject's real eyelid crease; keep it.
- **[Phase 1 — Grey pupil]** Root cause: the iris Principled BSDF kept its default specular and mirrored the studio behind the cornea. Prevention: iris `Specular IOR Level` = 0 (it sits in fluid, no air interface).
- **[Phase 1 — Grey sclera]** Root cause: a refractive cornea shell blocks shadow rays when caustics are off. Prevention: mix the cornea with a Transparent BSDF on shadow and diffuse rays; keep Principled for camera rays.
- **[Phase 1 — Dual normals]** Root cause: chaining micro into macro disables both in 2K mode. Prevention: N = normalize(N_macro + w·(N_micro − N_geometry)) with separate `macro_normal` and `micro_normal` nodes; only the micro node is switched off.
- **[Phase 1 — Lip gap]** Root cause: the fitted resting lips part by ~0.2 mm and show teeth. Prevention: `assemble_gate1_head.py` closes the gap (≤ 0.76 mm vertex shift near the lips); this is a small edit of the fitted geometry, so report it.
- **[Phase 1 — Render-only subdivision]** The `render_smooth` modifier has viewport level 0 and render level 1: metrics report the 17,821-vertex GNM mesh while the render uses the subdivided one. Phase 2 stitching must handle this modifier explicitly.
- **[Phase 1 — `/verify` range check]** Root cause: texture-driven inputs returned `in_range: null`, and `eye_iris` matched the sclera zone by its `eye` prefix. Prevention: inputs are now sampled at mesh vertices (p1–p99), and `iris` is matched before `sclera`.
- **[Phase 1 — Brow on the back of the head]** Root cause: 2D photo masks (eyebrow, eye) sampled through the camera also hit the occluded back of the skull; `face_closeup` never shows it. Prevention: AND every photo-space mask with a depth test against the first surface, and render the back of the head before submitting.
- **[Phase 2A — Head and Body coefficients differ]** Root cause: `gnm_head` and `gnm_body` have separate identity bases, and their `head`/`neck` joints sit at different heights (about 6 cm apart), so copying `face_*` coefficients or aligning by the head joint misplaces the head. Prevention: the head mesh is an exact sub-mesh of the body (17,821 vertices, body UV = head UV / 2 + (0, 0.5)); copy Gate 1 vertex positions through that map and align by eyes and skin surface. The `face_*` sliders only bring the body's own neck close before the blend.
- **[Phase 2A — Neck join]** Prevention: keep Gate 1 positions exactly down to the mid neck and solve a biharmonic displacement field between there and 45 mm beyond the head-mesh border. One connected mesh, so there is no gap and normals are shared.
- **[Phase 2A — Torso too deep]** Root cause: a frontal photo says nothing about front-to-back depth, and the shape prior alone gave a 97 cm chest. Prevention: add weak, explicitly assumed depth values and report them as assumptions, together with clothing allowances.
- **[Phase 2A — Photo proportions]** `test_body_fitted.png` shows a head-to-body ratio of about 6.0 (hair included), not 7.2-7.5. With the real-size Gate 1 head (219.5 mm) and a 164 cm target, body widths and lengths are scaled from chin to floor; the head therefore looks smaller than in the photo. Report it.
- **[Phase 2A — Fused toes]** GNM Body has one toe block per foot and no nails. Track A draws toe clefts and nails in `body_normal`/`body_albedo`; the silhouette stays fused.
- **[Phase 2A — Reusing Gate 1 materials]** Prevention: open a temporary copy of `gnm_head_gate1.blend` and swap the mesh, so shaders and packed textures stay identical; `body_skin` is a copy of `facial_skin` with the body maps. Its micro tile repeats 155 times because the body UV unit is about 1.7 m; the physical tile size (11 mm) equals the head's.
- **[Phase 2A — `render_smooth` in full mode]** With viewport level 0 the evaluated mesh keeps its vertex count, so neck delta E is measured without applying the modifier.
