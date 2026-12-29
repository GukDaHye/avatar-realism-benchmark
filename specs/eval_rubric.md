# Independent Evaluation Rubric — `garment-conversion-benchmark`

Evaluated ONLY by **Orchestrator & Verifier (Neon)** from raw `/verify` artifacts (`metrics.json`, `contact_sheet.png`, individual renders, and `license_audit.md`). Builder (Claude Code) NEVER assigns Gate PASS/FAIL.

---

## Gate 1 — Common 2D Preprocessing (`SAM 2` + De-lighting) & Auto-Fitting Engine (`fit_garment.py`)

### 1.1 Quantitative Hard Checks (ALL MUST PASS)
| Check | Pass Threshold |
|---|---|
| H200 Single-Folder Isolation | Zero `sudo`/`apt`, zero files in `~/.cache/huggingface` or outside `/home/higgs/garment-bench` |
| Mask Extraction (`SAM 2`, Apache 2.0) | Clean garment masks for ALL 3 photos (`garment_top_blazer`, `garment_bottom_skirt`, `garment_wrinkled_photo`) |
| Hanger & Floor Removal | **100% removal** of wooden hanger + metal hook (blazer), flat background (skirt), and hardwood floor (wrinkled shirt) — zero non-garment pixels retained |
| De-lighting Balance | Indoor directional shading gradient on `garment_wrinkled_photo` measurably reduced (`left/right L* diff < 4.0`, no washed-out color shift) |
| Auto-Fitting Clipping (Dummy Garments) | `clipping_pct_base < 0.3%` AND `clipping_pct_max < 0.3%` across dummy `outer` + `skirt` + `top` test `.glb` assets on GNM Body |
| Security Hygiene | `temp_input_residuals == 0` verified after both normal completion and forced-error cleanup test |
| `/verify` Harness Compliance | ACES 2.0 (+0.75 EV), FOV 40°, neutral studio HDRI, full 4 angles + back + fabric close-up + max-body comparison sheet rendered cleanly |

### 1.2 Visual Independent Scoring (100 points; Pass >= 80 AND zero Critical Fails)
| Criterion | Weight | Critical Fail Condition |
|---|---|---|
| **SAM 2 Mask Edge Precision (3 Photos)** | 30 | **CRITICAL FAIL** if wooden hanger, wall hook, or hardwood floor fragments remain attached, or collar/hem/sleeve silhouette is chopped off |
| **De-lighting Neutrality & Color Fidelity** | 20 | **CRITICAL FAIL** if navy blazer turns black/muddy, houndstooth tweed blurs away, or indoor yellow cast remains baked on the sage shirt |
| **Auto-Fitting Alignment & Weight/Morph Transfer** | 30 | **CRITICAL FAIL** if fitted dummy garment clips visibly through torso/shoulders/hips on either `base` or `max_weight_shoulder` body, or floats awkwardly off shoulders |
| **Open Boundaries, Thickness & Fabric PBR Baseline** | 20 | Closed/capped sleeves or collar, paper-thin z-fighting shell, or glossy plastic sheen on matte textile |

---

## Gate 2 — H200 Full-Spec 3+1 Track Benchmark (`Track A` vs `Track B` vs `Track C` [+ optional `Track D`])

All tracks consume the **exact same Gate 1 preprocessed outputs** and are fitted onto the **exact same GNM mannequin** (`assets/avatar/gnm_mannequin.*`) via `fit_garment.py`.

### 2.1 Quantitative Hard Checks (PER COMPLETED TRACK)
| Check | Pass Threshold |
|---|---|
| Full-Precision H200 Telemetry | `peak_vram_gb`, `cold_start_sec`, `warm_infer_sec` logged separately (no int8 quantization compromise) |
| Web-Ready Decimated Mesh | `web_poly_count <= 25,000` tris (raw poly count also recorded) |
| Body-Garment Clipping (`base`) | `< 0.3%` unmasked body vertices penetrating garment surface |
| Body-Garment Clipping (`max_weight_shoulder`) | `< 0.3%` unmasked body vertices penetrating garment surface |
| PBR Channels & Anti-Plastic Range | `base_color`, `normal`, `roughness`, `sheen` all present; matte textile `roughness_median` within `0.70–0.95`, `metallic <= 0.05` |
| Temp Image Deletion | `temp_input_residuals == 0` verified after every garment conversion |
| Isolation Compliance | `isolation_clean == true` (zero files written outside `/home/higgs/garment-bench`) |
| License Compliance | Zero NC models (`RMBG-2.0`, `MoGe-2`, etc.), zero Korea-excluded licenses (Hunyuan3D); all sub-dependencies audited |

### 2.2 Visual Independent Scoring (100 points per Track averaged across 3 garments; Pass >= 75 AND zero Critical Fails)
| Criterion | Weight | Critical Fail Condition |
|---|---|---|
| **Front-View Garment Fidelity (vs Input Photo)** | 25 | Unrecognizable garment silhouette, lost notched lapels/buttons (blazer), destroyed houndstooth weave (skirt), or lost collar/placket/pocket (shirt) |
| **Back-View & 3D Structural Completion** | 20 | **CRITICAL FAIL** if back side is blank/smeared/mirrored-front-buttons or collapses flat like a 2D billboard in `side`/`back` views |
| **Collar, Sleeve & Hem Openness** | 15 | **CRITICAL FAIL** if neck collar, cuffs, or skirt hem remain sealed/capped or intersect neck/wrists |
| **Fit Quality & Clipping (`base` & `max` Body)** | 20 | **CRITICAL FAIL** if visible body penetration occurs on `base` or `max_weight_shoulder` body |
| **Photorealistic Fabric PBR (Anti-Plastic)** | 20 | **CRITICAL FAIL** if fabric renders like glossy plastic/vinyl/porcelain or lacks micro-weave normal & matte cloth sheen in `fabric_closeup` |

---

### 2.3 Mode 1 (Front-only) vs Mode 2 (Front + Back) Additional Rubric
Every completed track is evaluated in BOTH **Mode 1 (`front_only`)** and **Mode 2 (`front_back`)** using `full_back` (180°) renders + quantitative metrics:
| Metric / Criterion | Target / Evaluation Scope |
|---|---|
| **Back-Side Structural Details (`full_back` 180°)** | Blazer: center-back seam, princess seams, center back vent (slit); Skirt: concealed center-back zipper, waist darts, back kick slit; Shirt: back shoulder yoke, center box pleat, natural wrinkles |
| **Front/Back Side-Seam Continuity (`side_seam_delta_e`)** | Lab ΔE2000 across left/right side seam boundary (`<= 3.5` good, `<= 2.0` excellent) + visual pattern alignment (houndstooth weave continuity!) |
| **Incremental Cost (Time & VRAM)** | Log exact Δ Cold/Warm time (s) and Δ Peak VRAM (GB) for Mode 2 vs Mode 1 |
| **Production UX Verdict** | Evidence-backed judgment on whether Mode 2 visual gain justifies asking users to photograph both front & back |

### 2.4 Phase 2.5 — Overfit Air-Gap & Dynamic Motion (`RWT + SpringBone` vs `NVIDIA Warp GPU XPBD`)
Evaluated on the **top 1–2 tracks** from Gate 2 across all 3 garments over **24 dynamic frames (arm raise 45° + walk in place)**:
| Metric / Criterion | Target / Evaluation Scope |
|---|---|
| **Non-Sticking Overfit Air Gap** | Anchored only at shoulders / collar / waistband (3–5 mm); chest, waist ease, sleeves, and skirt hem keep natural air gap and gravity drape (NO shrinkwrap sticking!) |
| **Dynamic Clipping Rate (24 frames)** | Peak & mean body-garment penetration `< 0.3%` across all 24 frames (arm raise 45° + walk in place) |
| **Flow, Secondary Motion & Wrinkle Realism** | Natural skirt swing, jacket hem inertia, underarm folding, and fabric-appropriate stiffness (wool vs tweed vs cotton) |
| **Compute & Web (Three.js/R3F) Budget** | H200 runtime (bake/sim sec, peak VRAM GB) vs estimated Three.js/R3F 60fps runtime load (bone count, morph/vertex cache size, draw calls) |
| **Dual Production Recommendation** | Separate final recommendation for **(A) Realtime R3F Web Viewer** vs **(B) High-Realism Preview/Lookbook** |

## Track D (Optional Control — `SAM 3D Objects`) Rule
- If `facebook/sam-3d-objects` gated approval is absent or environment conflict is severe, **DO NOT BLOCK**. Document exact reason & HTTP/error evidence and mark Track D as `SKIP` in Gate 2 and Phase 3 reports.

## Failure Recovery Policy
- **Max 3 attempts per Gate.**
- If the same defect persists for 2 consecutive attempts, discard the flawed approach, redesign cleanly from root cause, update `CLAUDE.md` Section 7, and execute Attempt 3.
- If Attempt 3 still fails, trigger Hard Blocker #3 and preserve `/home/higgs/garment-bench` for inspection.
