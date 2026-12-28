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
