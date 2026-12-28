# Independent Evaluation Rubric (`eval_rubric.md`)

Evaluated ONLY by **Orchestrator & Verifier (Neon)** from raw `/verify` artifacts (`metrics.json`, `contact_sheet.png`, individual angle renders, and close-up crops). Builder (Claude Code) NEVER assigns Gate PASS/FAIL.

---

## Gate 1 — Photorealistic Bald GNM Head (`test_selfie.png`)

### 1.1 Quantitative Hard Checks (ALL MUST PASS)
| Check | Pass Threshold |
|---|---|
| Peak GPU VRAM | `< 15.0 GB` (15,360 MiB) across all subprocesses |
| VRAM Cleanup | Residual GPU memory returns to baseline (`< 500 MiB` delta) after subprocess exit |
| Texture Resolution | Close-up albedo/normal/roughness `>= 4096x4096`; full-body downscale `2048x2048` available |
| Layer Separation | `bare_albedo`, `composite_albedo`, `micro_normal_tile`, `roughness_map`, `sss_weight_map`, and at least 5 element masks (`mole_mask`, `blemish_mask`, `redness_mask`, `dark_circle_mask`, `tzone_oil_mask`) present as separate files |
| PBR Zones | Distinct material/shader zones for facial skin (SSS + Fuzz/Sheen), lips, eyeball cornea (Clearcoat >= 0.85, roughness <= 0.06), and bald scalp |
| Mesh & UV Integrity | Valid GNM head topology (~17,821 verts / 35,324 tris), zero NaN vertices, UV out-of-bounds `< 1.0%` |
| Camera/Render Compliance | FOV 35–45°, ACES Filmic (or calibrated Filmic/AgX tone mapping logged), neutral studio HDRI, 4 angles (`front`, `left45`, `right45`, `side`) |

### 1.2 Visual Independent Scoring (100 points total; Pass requires >= 80 AND zero Critical Fails)
| Criterion | Weight | Critical Fail Condition |
|---|---|---|
| **Identity Likeness & Proportions** | 25 | Unrecognizable compared to `test_selfie.png` or severe geometric warping in 45°/90° side views |
| **Right Cheek Mole Preservation** | 15 | **CRITICAL FAIL** if the prominent right cheek mole (viewer-left) is erased, blurred away, or misplaced |
| **De-lighting & Side/Back Completion** | 15 | **CRITICAL FAIL** if strong directional window shadow/highlight from selfie remains baked on left/right cheeks or visible seam/streak on ear/temple/back-of-head |
| **Anti-Porcelain / Anti-Plastic Realism** | 20 | **CRITICAL FAIL** if skin looks like smooth wax/porcelain/plastic doll, or lacks visible micro-relief/pore texture in close-up (`7.9 px/mm`), or lacks natural SSS/sheen |
| **Skin Spec Compliance (Keep / 10-15% Soften / Off)** | 15 | Over-smoothed >25% ("AI/watercolor filter"), or distracting acne/blemishes left unclean, or unnatural redness/pale lifeless complexion |
| **Bald Scalp & Eye Realism** | 10 | Baked dark hair patches/smears on scalp/forehead, or dead/matte eyes without corneal catchlights |

---

## Gate 2 — Track A (`GNM Body`) vs Track B (`SAM 3D Body → MHR`)

Both tracks MUST mount the **exact Gate 1 verified head & skin asset** (byte-identical head parameters & textures).

### 2.1 Quantitative Hard Checks (PER TRACK)
| Check | Track A Threshold | Track B Threshold |
|---|---|---|
| Peak GPU VRAM | `< 15.0 GB` | `< 15.0 GB` |
| Serial GPU Lock | Executed under `/tmp/gpu_bench.lock` | Executed under `/tmp/gpu_bench.lock` |
| Neck Seam Gap (max 3D gap at boundary) | `<= 0.5 mm` (seamless shared topology target `0.0 mm`) | `<= 2.0 mm` (stitched/blended seam) |
| Neck Skin Tone Continuity (Lab ΔE2000 across seam) | `<= 3.0` | `<= 4.5` |
| A-Pose Normalization | Canonical A-Pose (arm abduction 30–50°, vertical upright, feet on Y=0 or Z=0 ground plane) | Canonical A-Pose matched within ±5° |
| 3 Framings × 4 Angles Captures | All 12 views rendered (`full_body`, `upper_body`, `face_closeup` × `0°, -45°, +45°, 90°`) | All 12 views rendered for BOTH `fitted` and `loose` body inputs |
| Clothing Volume Distortion (`fitted` vs `loose`) | N/A (parametric sliders, baseline reference) | Measured and reported: shoulder width Δ%, chest/waist/hip circumference Δ%, total volume Δ%, vertex-to-surface Chamfer/Hausdorff mm |

### 2.2 Visual Independent Scoring (100 points per Track; Pass requires >= 78 AND zero Critical Fails)
| Criterion | Weight | Critical Fail Condition |
|---|---|---|
| **Head Preservation (Gate 1 Fidelity)** | 20 | Facial appearance/mole/skin quality degrades compared to Gate 1 |
| **Neck Join Geometry & Seam Continuity** | 25 | **CRITICAL FAIL** if visible gap, sharp step, floating head, twisted neck normal, or abrupt skin-color line at neck boundary in `upper_body` or `face_closeup` |
| **Body Proportions & Silhouette Fidelity** | 25 | Severe anatomical distortion, broken limbs/hands/feet, or gross mismatch to `test_body_fitted.png` |
| **Skin & Material Continuity (Face → Neck → Body)** | 15 | Noticeable roughness/gloss/color discontinuity between head and torso |
| **Framing & Benchmark Comparability** | 15 | Mismatched lighting, scale, or camera framing preventing side-by-side comparison |

---

## Failure Recovery Policy
- **Attempt 1 fails:** Neon issues pinpoint defect list + target metric/visual fix to Builder; Builder updates `CLAUDE.md` Section 7 and fixes.
- **Attempt 2 fails on SAME defect:** STOP patching. Discard flawed module, redesign cleanly from root cause, log architectural change in `CLAUDE.md`, and run Attempt 3.
- **Attempt 3 fails:** Trigger Hard Blocker #3 and report full root-cause findings to user.
