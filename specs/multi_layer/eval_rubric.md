# Independent Evaluation Rubric — `multi-layer-benchmark`

Evaluated **exclusively by Orchestrator & Verifier (Neon)** from raw `/verify` artifacts (`metrics.json`, Cycles renders from `.blend`, real Headless Chrome WebGL2 Three.js/R3F renders from `.glb`, and `license_audit.md`). Builder (Claude Code) NEVER assigns Gate PASS/FAIL.

---

## 1. Scoring Architecture (Pass/Fail Pre-Gate + 100-Point Visual Realism + Visual Veto)

### 1.1 Pass/Fail Quantitative & Compliance Pre-Gate (0 Points — ALL MUST PASS)
| Pre-Gate Check | Mandatory Pass Threshold |
|---|---|
| **Body ↔ Garment Penetration (Static & Dynamic 24f)** | `< 0.05%` across ALL visible layers on BOTH dense `.blend` AND web `.glb` |
| **Garment ↔ Garment Inter-Layer Penetration (Static & Dynamic 24f)** | `< 0.05%` for ALL active pairs (`Top↔Bottom`, `Top↔Jacket`, `Bottom↔Jacket`) on BOTH dense AND web |
| **White Tee Anti-Blowout & PBR Channels** | Inner tee albedo `sRGB <= 0.88`, rendered clipped white `<= 2.0%`; all 3 garments have 2K `base_color`, `normal`, `roughness` (`0.74–0.90`), `sheen` (`0.22–0.50`), `metallic <= 0.02`, AO |
| **Web Asset Budget & Telemetry** | Per-layer Draco `.glb` (`<= 30k` tris, `<= 5 MB`), `int16` cache MB, H200 `peak_vram_own_gb` (`residual_vram_own_mib == 0`), Cold/Warm s, and real Chrome WebGL2 R3F `ms/frame` (3× median) logged |
| **Security & Isolation Hygiene** | `temp_input_residuals == 0`, `isolation_clean == true` (zero files outside `/home/higgs/multi-layer-bench`, zero `sudo`/`apt`, concurrent folders untouched) |
| **Pure Commercial License Audit** | **ZERO** banned NC/GPL packages installed or loaded (`nvdiffrast`, `cuBVH`, `RMBG-2.0`, `CGAL`, `libigl`, `sentfromspacevr`, `plyfile`, `easydict`) |

---

### 1.2 Independent Visual Quality Rubric (100 Points Total — Neon Only)
Pass threshold: **`>= 80 / 100`** AND **zero Visual Veto triggers**.

| Criterion | Max Points | Detailed Visual Assessment Anchors |
|---|---|---|
| **① 허리선 처리 (Waistline Handling — Untucked & Tucked-in)** | **25** | **Untucked (Case 2A):** Overfit tee drapes naturally over charcoal trouser waistband with realistic air gap & zero trouser button/waistband poking through. **Tucked-in (Case 2B):** Soft natural cotton jersey blousing gathers above the structured charcoal waistband with belt loops/button cleanly visible and **ZERO tucked tee hem poking or ghosting through the trousers**! |
| **② 3-Layer 실루엣 & 소재 대비 (3-Layer Silhouette & Fabric Stiffness Contrast)** | **25** | Unmistakable visual & physical distinction between (a) soft flowing matte white cotton jersey tee, (b) structured charcoal wide-leg pleated wool-twill trousers (crisp pleats, waistband, buttoned back welt pockets), and (c) structured camel wool blazer (crisp padded shoulders, clean notched lapels, flap pockets, center-back vent — ZERO paper crumpling, ZERO latex clinging across all 3 layers!). |
| **③ 이너 가시성 & 프린트 보존 (Inner Visibility & Print Preservation)** | **25** | Open front of the camel blazer frames the white tee cleanly, keeping diagonal black cursive `Creativity doesn't sleep` tack-sharp, unclipped, un-crushed, and naturally recessed inside the blazer opening (`open_jacket_lettering_closeup` + WebGL2 R3F). |
| **④ 동적 모션 안정성 (24-Frame Dynamic Motion Stability)** | **25** | Across 90° arm abduction (`F00–07`), 1 walk cycle (`F08–15`), and ±25° torso rotation (`F16–23`): zero inner tee sleeve piercing jacket elbows/armpits, zero thigh/knee trouser penetration, natural layered sway & fold evolution in BOTH Cycles and real Chrome WebGL2 R3F! |

---

### 1.3 Instant Visual Veto (`< 50 Points` → IMMEDIATE FAIL & REDESIGN)
ANY ONE of the following triggers an **automatic score `< 50` and immediate Gate FAIL**:
1. **Tucked-in Tee Bleeding Through Trousers:** Any portion of the tucked inner tee pokes outside the charcoal trouser hips/waist/pelvis.
2. **Inner Sleeve Piercing Jacket:** During standing or 90° arm raise / walk / twist, the white tee sleeve pokes through the camel blazer sleeve, elbow, or armpit.
3. **Paper-Crumpled Jacket:** The structured camel blazer collapses, buckles, or crumples like thin tissue/paper instead of holding crisp tailored shoulders and lapels.
4. **Latex 3-Layer Sticking:** All 3 garments shrinkwrap/cling to skin and each other like painted-on latex instead of exhibiting realistic layered air gaps and thickness.

---

## 2. Gate Checkpoints
- **Gate 1 (Phase 1 — 3-Garment Preprocessing & Material Presets):** `SAM 2.1` + De-lighting on all 6 photos (`tee_lettering_{front,back}.jpg`, `bottom_{front,back}.png`, `jacket_{front,back}.png`), zero halo/shadow bleed, 2K crisp textures, 3 distinct fabric PBR & Warp stiffness presets, `temp_input_residuals == 0`.
- **Gate 2 (Phase 2 — 2-Layer Top + Bottom: Untucked vs Tucked-in):** Case 2A (`L0 Body → L1 Bottom → L2 Top`) and Case 2B (`L0 Body → L1 Top → L2 Bottom` + blousing + occlusion mask + `-3 mm` push-in). Both `< 0.05%` penetration & visual pass.
- **Gate 3 (Phase 2.5 — 3-Layer Top + Bottom + Open Jacket):** Sequential `NVIDIA Warp GPU XPBD` (`L0 → L1 → L2 → L3 Open Jacket`) in both tucked-in and untucked styles; crisp open-front lettering exposure, shoulder/collar integrity, sleeve clearance `< 0.05%`.
- **Phase 3 (24-Frame Dynamic Motion & Web R3F Mix-and-Match Architecture Comparison):**
  - **Arch A (Realtime Slot Mix-and-Match):** Standard slot ease + shared `rin-23` MIT RWT + `SpringBone` + **R3F runtime occlusion mask** (measure real browser swap latency ms, fps / `ms/frame`, penetration `< 0.05%`, GLB sizes).
  - **Arch B (Hybrid Server Sequential XPBD):** H200 sequential `NVIDIA Warp GPU XPBD` → multi-layer `int16` vertex cache played in real Chrome WebGL2 R3F (measure H200 Cold/Warm s, VRAM GB, cache MB, fold quality, penetration `< 0.05%`, R3F `ms/frame`).
- **Phase 4 (Reports, Web Share Deliverables, Local Integrity Gate & Scoped H200 Cleanup):**
  - `deliverables/multi_layer_web_share/`: separate mix-and-match `.glb` (`top.glb`, `bottom.glb`, `jacket.glb` + `occlusion_masks.json`), combined 3-layer `.glb` (`outfit_3layer_combined.glb`), interactive offline `index.html` (supporting live layer toggle & tucked/untucked preview in Chrome WebGL2).
  - Cleanup deletes ONLY `/home/higgs/multi-layer-bench` and `/tmp/gpu_multilayer.lock`, preserving `~/.ssh/authorized_keys` (`hair-bench-temp`) and all other project folders per user approval.
