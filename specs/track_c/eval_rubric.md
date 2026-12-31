# Independent Evaluation Rubric — Track A (Frozen Baseline) vs Track C

Evaluated **exclusively by Orchestrator & Verifier (Neon)** from identical-camera Cycles renders (`.blend`, ACES 2.0 +0.75 EV, 5600K studio HDRI, FOV 40°), real Chrome WebGL2 R3F / `<model-viewer>` captures (`.glb`), and full dependency license audits.

## 1. Pass/Fail Pre-Gate (0 Points — Mandatory)
- Static & dynamic body↔garment and inter-layer penetration `< 0.05%`
- White cotton albedo `sRGB <= 0.88`, rendered clipped white `<= 2.0%`
- Draco GLB sizes, VRAM (own & residual `0 MiB`), Cold/Warm inference times, and 3× repeated Chrome WebGL2 R3F `ms/frame` logged
- Pure commercial license audit PASS (zero `nvdiffrast`, `cuBVH`, `RMBG-2.0`, `CGAL`, `libigl`, `sentfromspacevr`, `plyfile`, `easydict`)

## 2. Independent Visual Score (100 Points — 4 × 25 pts, Pass >= 80, Visual Veto < 50)
1. **① 오버핏 공기층·실루엣 및 소재 강성 대비 (25 pts):** Drop shoulder, non-sticking air gap, collar rib structure, and (for 3-layer) clear stiffness contrast between soft jersey, tailored trousers, and structured camel blazer.
2. **② 천 주름·원단 질감·흰색 노출 제어 (25 pts):** Natural vertical drape folds, cotton/twill/wool micro-weave & matte roughness/sheen, zero blown-out white highlights under ACES 2.0.
3. **③ `Creativity doesn't sleep` 필기체 선명도·앞/뒤 분리·오픈 자켓 완성도 (25 pts):** Crisp calligraphic strokes, zero back bleed/hallucination, seamless side seam (`ΔE2000`), clean open blazer front + taupe satin lining framing the inner print.
4. **④ 동적 24프레임 모션 뚫림 없음 및 R3F WebGL2 실제 화면 품질 (25 pts):** Zero poke-through across 90° arm abduction + 1 walk cycle + ±25° torso rotation (`rin-23` MIT RWT + `SpringBone` vs `NVIDIA Warp GPU XPBD + int16 cache`), plus real Chrome WebGL2 R3F & `<model-viewer>` fidelity.

## 3. Instant Visual Veto (< 50 Points)
Latex clinging, blown-out white blob, unreadable smeared lettering or back bleed/hallucination, blocked open jacket front, or sleeve/waistline penetration.
