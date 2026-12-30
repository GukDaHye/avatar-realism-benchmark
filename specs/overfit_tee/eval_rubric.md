# Independent Evaluation Rubric — `overfit-tee-benchmark`

Evaluated **exclusively by Orchestrator & Verifier (Neon)** from raw `/verify` artifacts (`metrics.json`, Cycles renders, Headless Chromium WebGL2 R3F / `<model-viewer>` captures, and `license_audit.md`). Builder (Claude Code) NEVER assigns Gate PASS/FAIL.

---

## 1. Scoring Architecture (Pre-Gate + 100-Point Visual Quality + Visual Veto)

### 1.1 Pass/Fail Quantitative & Compliance Pre-Gate (0 Points — ALL MUST PASS)
Failure on ANY Pre-Gate item blocks Gate PASS regardless of visual score.

| Pre-Gate Check | Mandatory Pass Threshold |
|---|---|
| **Static Body-Garment Clipping** | `< 0.05%` unmasked body vertices penetrating garment on BOTH dense mesh AND web GLB |
| **Dynamic Body-Garment Clipping (Phase 2.5)** | `< 0.05%` peak & mean across all 24 frames (90° arm abduction + walk + torso rotation) |
| **White Albedo & Anti-Blowout Guard** | Cotton albedo max `sRGB <= 0.88` (`<= 224/255`); rendered clipped pure-white garment pixels (`RGB >= 250`) `<= 2.0%` |
| **PBR Channels & Matte Cotton Range** | `base_color` (>= 2K), `normal`, `roughness` (median `0.78–0.90`), `sheen` (`0.25–0.42`), `metallic <= 0.02`, fold AO present |
| **Web Packaging Budget (Phase 3 Standalone)** | Draco-compressed `.glb` targeting `2–4 MB` (`<= 6 MB` hard max), centered `(0,0,0)`, 2K embedded PBR, interior thickness / `doubleSided` |
| **H200 Telemetry & Asset Budget** | `peak_vram_gb` (own + whole GPU), `cold_start_sec`, `warm_infer_sec`, GLB MB, `int16` cache MB, R3F ms/frame logged |
| **Security & Isolation Hygiene** | `temp_input_residuals == 0`, `isolation_clean == true` (nothing outside `/home/higgs/garment-tee-bench`, zero `sudo`/`apt`, `/home/higgs/hair-bench*` untouched) |
| **Pure Commercial License Audit** | **ZERO** banned NC/GPL packages imported or executed (`nvdiffrast`, `cuBVH`, `RMBG-2.0`, `CGAL`, `sentfromspacevr/robust-weight-transfer`) |

---

### 1.2 Independent Visual Quality Rubric (100 Points Total — Neon Only)
Pass threshold: **`>= 80 / 100`** AND **zero Visual Veto triggers**.

| Criterion | Max Points | Detailed Visual Assessment Anchors |
|---|---|---|
| **① 오버핏 공기층 & 실루엣 (Overfit Air-Gap & Silhouette)** | **25** | Clear drop-shoulder seam beyond natural acromion; generous air gap at chest, waist, lower back, and sleeve cuffs verified in `left45`, `right45`, and `waist_armpit_airgap_closeup`; garment hangs freely under gravity from shoulders only — ZERO shrinkwrap/latex clinging to bust, ribs, or abdomen. |
| **② 흐늘거리는 천 주름 & 원단 질감 (Soft Cotton Jersey Drape & Texture)** | **25** | Distinct, soft vertical gravity folds and underarm/hem pleats readable under ACES 2.0 soft key light; fine knit/cotton jersey micro-texture & matte roughness visible without plastic sheen; subtle shaded white tonal gradation (no flat overexposed white blob); fold creases exhibit realistic AO shadow depth. |
| **③ 필기체 선명도 & 뒷면/옆선 완성도 (Cursive Sharpness & Back/Side-Seam Quality)** | **25** | Front diagonal `Creativity doesn't sleep` thin calligraphic strokes, apostrophe, and loops remain crisp, straight-angled, and readable in `front` and `lettering_closeup` (and WebGL2 R3F capture). Back panel is clean plain white jersey: **Mode 1** judged on zero-bleed plain-white inference accuracy vs ground truth; **Mode 2** judged on fidelity to `tee_lettering_back.jpg`. Side seams (`left45`/`right45`) show seamless brightness/color continuity (`side_seam_delta_e <= 2.0` excellent, `<= 3.5` acceptable). |
| **④ 동적 움직임 자연스러움 (Dynamic 24-Frame Motion Naturalness)** | **25** | *(Gate 2 static runs evaluate static drape readiness / 75-pt normalized scale; Phase 2.5 evaluates full 100 pts including this 25-pt block.)* Across 90° arm abduction, 1 walk cycle, and ±25° torso rotation: natural sleeve lift & drop, soft hem sway/lag, evolving dynamic folds without armpit webbing, rubber stretching, or stiff cardboard board movement. |

---

### 1.3 Instant Visual Veto (`< 50 Points` → IMMEDIATE FAIL & REDESIGN)
Regardless of passing ALL quantitative Pre-Gate numbers, ANY ONE of the following triggers an **automatic score `< 50` and immediate Gate FAIL**:
1. **Latex / Shrinkwrap Clinging:** Tee visibly hugs bust, stomach, waist, or back like tight activewear instead of hanging with overfit air gap.
2. **Blown-Out Flat White Mass:** White jersey washes out to uniform clipping white where folds, drape, and fabric grain vanish.
3. **Smeared / Unreadable Cursive Lettering:** `Creativity doesn't sleep` thin strokes break, blur into grey mush, warp unnaturally, or clip off.
4. **Mode 1 Back Lettering Bleed / Duplication:** In Mode 1 (Front-only), ANY dark ink bleed-through, mirrored text, or ghosting of `Creativity doesn't sleep` appears on the back panel.

---

## 2. Gate-by-Gate Checkpoints

### Gate 1 — Preprocessing (`SAM 2.1` + Bright-on-Bright Edge Refinement + De-lighting)
- **Pass Criteria:**
  - 0% loss of crew-neck collar rib, sleeve cuffs, or bottom hem on both `tee_lettering_front.jpg` and `tee_lettering_back.jpg`.
  - 0% grey halo outline around white tee edges on dark-checkerboard diagnostic preview.
  - De-lighting left-right `|ΔL*| <= 0.30` on both front and back, white cotton albedo capped `sRGB <= 0.88`, black cursive strokes preserved at crisp full contrast without graying out or erosion.
  - `temp_input_residuals == 0`, `isolation_clean == true`.

### Gate 2 — 2×2 Matrix (`Track C` vs `Track A` × `Mode 1` vs `Mode 2`)
- All 4 cases rendered identically via `/verify` (6 Cycles views + real Headless Chromium WebGL2 Three.js/R3F capture) + unified side-by-side 2×2 comparison sheet (front, back, side seam, lettering close-up, air-gap close-up).
- Explicitly verifies:
  1. Mode 1 (`front_only`) never reads `tee_lettering_back.jpg` (enforced in code + audit log) and produces a clean plain back.
  2. Quantifies exact Mode 2 gain over Mode 1 (back accuracy, side-seam `ΔE2000`, runtime/VRAM delta).
  3. Compares Track C vs Track A on air-gap silhouette, jersey fold realism, lettering sharpness, VRAM/speed, and license cleanliness.

### Phase 2.5 — Dynamic Cloth Physics (`Physics 1: MIT RWT + SpringBone` vs `Physics 2: NVIDIA Warp GPU XPBD`)
- Evaluated on Gate 2 winner (and Track C Mode 2 baseline) over 24 frames:
  - Frames 0–7: Arm abduction to 90° & return
  - Frames 8–15: 1 walk-in-place cycle
  - Frames 16–23: Upper torso left/right rotation
- Captures multi-frame comparison strips + real Headless Chromium WebGL2 R3F playback metrics (`ms/frame`, GLB MB, `int16` cache MB, H200 VRAM & Warm s, dynamic clipping `< 0.05%`).

### Phase 3 — Standalone Web Packaging, Local Sync & VRAM Release (Remote Auto-Cleanup DISABLED)
- `deliverables/overfit_tee_web_share/`:
  - `overfit_tee_standalone.glb` (overall winner, avatar removed, centered `(0,0,0)`, interior thickness/`doubleSided`, embedded 2K PBR, Draco `2–4 MB`).
  - `overfit_tee_standalone_mode1_ref.glb` (best Mode 1 standalone reference).
  - `index.html` (`<model-viewer>` ACES tone mapping, `exposure="0.95"`, neutral background) verified via real Headless Chromium screenshot (front, 45°, back, collar/hem interior check).
- Local Integrity Gate (`> 0 bytes` on all reports, sheets, GLBs, caches) verified after `rsync`.
- **Remote Auto-Cleanup DISABLED (User Override):** Stop ONLY any lingering GPU processes belonging to `/home/higgs/garment-tee-bench` (verify 0 own GPU processes in `reports/overfit_tee/cleanup_verification.txt`). **DO NOT delete `/home/higgs/garment-tee-bench`, `.env`, or `~/.ssh/authorized_keys`.**

## Failure Recovery Policy
- Max 3 attempts per Gate.
- If the same defect persists across 2 consecutive attempts, STOP patching, discard the flawed design, log root cause in `CLAUDE.md`, redesign cleanly, and execute Attempt 3.
