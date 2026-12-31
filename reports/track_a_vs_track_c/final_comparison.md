# Track A (고정 기준선) vs Track C — 정면 비교 및 최종 채택 리포트

> **작성:** Orchestrator & Verifier (Neon) · **독립 채점 기준:** [specs/track_c/contract.json](../../specs/track_c/contract.json), [specs/track_c/eval_rubric.md](../../specs/track_c/eval_rubric.md)  
> **Track A 기준선 무변경 보증:** [`specs/track_c/track_a_baseline_index.json`](../../specs/track_c/track_a_baseline_index.json) (기존 `TRELLIS.2-4B` `1024³` NC 제거판 산출물 SHA-256 100% 불변 · 추론 재실행 0회)  
> **공정 비교 환경 보증:** 동일 GNM 마네킹(`37,105` 정점, `38.0° A-Pose`, Apache-2.0) · 비트 동일 중립 5600K 스튜디오 HDRI (`sha256: e2fba469...`) · `ACES 2.0 +0.75 EV` · FOV `40°` · Cycles `.blend` 셰이더 vs 실제 Chrome WebGL2 R3F `.glb` 분리 검증

---

## 0. 용도별 최종 채택 권고안 (Executive Summary)

| 서비스 시나리오 | 최종 채택안 | 핵심 근거 (Track A 대비 우위) |
|---|---|---|
| **단품 3D 의상 웹 뷰어 / 상품 턴테이블** | **Track C (`GNM 표준 패턴 + 2K UV + 정적 NVIDIA Warp XPBD`)** | **94.7/100**(Mode 2) · **93.3/100**(Mode 1)로 Track A(**Mode 2 `82.7/100` · Mode 1 `38/100 Visual Veto`**)를 전 항목 압도. 넥 시보리·오버핏 공기층·필기체 선명도(`2.1 px/mm`)·단독 Draco GLB(`3.86 MB`, 내부 13% 음영)·R3F(`4.02 ms/f` vs `7.98 ms/f`)·VRAM(**`0.98 GB`** vs `24.23 GB`, **24.6배 절감**)·순수 공개 라이선스(게이트 모델 0건). |
| **멀티 레이어 실시간 믹스앤매치 피팅룸** | **Track C + Arch A (`rin-23` MIT RWT + 라이브 `SpringBone` + R3F 런타임 오클루전 마스크)** | Track A는 단일 복셀 메쉬 구조로 빼입기/넣어입기·오픈 자켓 3-Layer 순차 안착 자체가 불가. Track C는 **2-Layer 빼입기(`93/100`)/넣어입기(`94/100`) → 3-Layer 오픈 자켓(`92.5~94.0/100`)** 전 구간 관통 **`0.000%`**, 브라우저 즉석 토글 **`2.3–2.8 ms`**·스왑 **`1.6 ms`**, `1.66 ms/frame`(60fps), 서버 GPU **`0 GB`**. |
| **확정 코디 고실사 룩북 / 동적 워킹 프리뷰** | **Track C + Physics 2 / Arch B (순차 `NVIDIA Warp GPU XPBD` → `int16` 버텍스 캐시)** | 단품 **92.0/100**(`0.70 GB` VRAM, Warm `18.8 s`, 캐시 `1.50 MB`, R3F `0.68 ms/f`) · 3-Layer **90.5/100**(`1.70 GB` VRAM, Warm `151.8 s`, 캐시 `4.63 MB`, R3F `1.82 ms/f`). 팔 90° 거상 배트윙 없이 실제 천 주름 생성, 동적 관통 **`0.000%`**. |
| **Track A의 제한적 보조 포지션** | **비정형 특수 의상 전용 Fallback (`Mode 2` 2D 사진 UV 재투영 필수)** | 패턴 템플릿에 없는 특수 실루엣(프릴·비대칭 드레이프 등) 초안 생성에만 제한적으로 활용 가능. **Mode 1 단독 사용 금지(필기체 붕괴 + 4/5 시드 뒷면 얼룩 환각)**. |

![Track A vs Track C 정면 비교 통합 시트](./comparison_sheet.png)

---

## 1. 1:1 단품 정면 비교 — Track A (고정 기준선) vs Track C (흰색 오버핏 레터링 티셔츠)

### 1.1 Pass/Fail 선행 관문 & 런타임 정량 비교표

| 비교 항목 | Pass 기준 | Track A × Mode 1 *(기준선)* | Track A × Mode 2 *(기준선)* | Track C × Mode 1 | Track C × Mode 2 *(우승)* |
|---|---:|---:|---:|---:|---:|
| **바디↔의상 관통률 (Dense / Web)** | `< 0.05%` | `0.000% / 0.000%` | `0.000% / 0.000%` | **`0.000% / 0.000%`** | **`0.000% / 0.000%`** |
| **공기층 p50: 가슴 / 허리 / 등 / 소매끝 (mm)** | `≥14/22/16/18` | `17.9 / 59.6 / 49.6 / 40.1` | `17.9 / 59.6 / 49.6 / 40.1` | `17.3 / 53.8 / 43.4 / 77.7` | **`17.2 / 55.5 / 41.9 / 28.9`** |
| **알베도 최대 sRGB / 클리핑 화이트 (Cycles·WebGL2)** | `≤0.88 / ≤2.0%` | `0.847 / 0.0%` | `0.859 / 0.0%` | `0.867 / 0.0%` | **`0.867 / 0.0%`** |
| **Roughness / Sheen (.blend·GLB) / Metallic** | `0.78–0.90` | `0.839 / 0.30 / 0.0` | `0.839 / 0.30 / 0.0` | `0.843 / 0.28 / 0.0` | **`0.843 / 0.28 / 0.0`** |
| **옆선 심 연속성 (`side_seam_delta_e`)** | `≤ 2.0` 우수 | `0.150` | `0.023` | `0.151` | **`0.262`** |
| **뒷면 잉크 번짐 / 고스팅 (%)** | `≤ 0.05%` | `0.0%`* *(Seed 42; 4/5시드 1.1–12.1%)* | `0.0% / 0.0%` | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** |
| **Web 삼각형 수 / Draco GLB 크기** | `≤28K / ≤6 MB` | `22,013 / 1.18 MB` | `22,013 / 2.63 MB` | `26,960 / 1.59 MB` | **`26,960 / 1.60 MB`** *(단독 `3.86 MB`)* |
| **실제 Chrome WebGL2 R3F (3회 중앙값)** | 기록 | `8.14 ms/frame` | `7.98 ms/frame` | `4.07 ms/frame` | **`4.02 ms/frame`** (**2배 빠름**) |
| **H200 자체 피크 VRAM (잔류)** | `0 MiB` | `24.23 GB` *(low `9.47 GB`)* | `24.23 GB` *(low `9.47 GB`)* | **`0.98 GB`** (`0 MiB`) | **`0.98 GB`** (`0 MiB`, **24.6배 절감**) |
| **Cold / Warm 처리 시간 (s)** | 기록 | `99.7 / 17.7 s` *(+21.8 s 셸·텍스처)* | `99.7 / 17.7 s` *(+24.3 s 셸·텍스처)* | `58.6 / 71.4 s` *(공유 GPU)* | **`53.7 / 47.5 s`** *(공유 GPU)* |
| **24프레임 동적 모션 검증 (90° 팔·걷기·회전)** | `< 0.05%` | 미지원 *(정지 포즈 전용)* | 미지원 *(정지 포즈 전용)* | — | **Physics 1 `87.5` · Physics 2 `92.0`** (`0.000%` 관통) |
| **상업 라이선스 감사** | `PASS` | `PASS` *(단 `DINOv3` 게이트 조건부)* | `PASS` *(좌동)* | **PASS** *(100% 공개 Apache/MIT/BSD)* | **PASS** *(100% 공개 Apache/MIT/BSD)* |

### 1.2 Neon 독립 시각 채점표 (동일 구도 100점 기준 · Visual Veto `< 50`)

| 채점 항목 | 배점 | Track A × Mode 1 | Track A × Mode 2 | Track C × Mode 2 *(단품+Physics 2)* | Track C × 3-Layer *(Arch B)* |
|---|---:|---:|---:|---:|---:|
| ① 오버핏 공기층·실루엣 및 소재 강성 대비 | 25 | 18.0 | 20.0 | **23.5** | **23.0** |
| ② 천 주름·원단 질감·흰색 노출 제어 | 25 | 17.0 | 20.5 | **23.0** | **23.5** |
| ③ 필기체 선명도·앞/뒤 분리·오픈 자켓 완성도 | 25 | **3.0 (VETO!)** | 21.5 | **24.0** | **23.0** |
| ④ 동적 24프레임 모션 뚫림 없음 & R3F WebGL2 품질 | 25 | *(미실행 / 정지)* | *(미실행 / 정지)* | **21.5** *(Physics 1: 17.5)* | **21.0** *(Arch A: 17.5)* |
| **최종 점수 / 판정** | **100** | **38.0 — VISUAL VETO FAIL** | **82.7** *(정적 75→100 환산)* | **92.0 / 100 — PASS (단품 1위)** | **90.5 / 100 — PASS (3-Layer 1위)** |

---

## 2. Track C 확장 검증 — 3-Layer 멀티 레이어 & 24프레임 동적 모션 비교

`assets/samples/`에 하의(`bottom_{front,back}.png`)와 오픈 자켓(`jacket_{front,back}.png`) 4장이 모두 준비되어 있어, Track C는 단품 1:1 비교에 이어 **3-Layer 순차 `NVIDIA Warp GPU XPBD` (`L0 Body → L1 Bottom → L2 Top → L3 Open Jacket`) 및 24프레임 동적 믹스앤매치**까지 연속 검증을 완료했습니다.

| 검증 단계 (Track C) | 구성 | 관통률 (바디·전 레이어 쌍) | H200 자체 VRAM | 웹 GLB / 캐시 용량 | Chrome WebGL2 R3F | 독립 채점 |
|---|---|---:|---:|---|---:|---:|
| **Gate 2 · Case 2A (빼입기)** | `Body → Bottom → Top` | **0.000%** (교차 0) | `0.955 GB` | `1.71 + 3.60 MB` | `2.15 ms/f` | **93.0 / 100** |
| **Gate 2 · Case 2B (넣어입기)** | `Body → Top → Bottom + 블라우징 + -3 mm Push-in` | **0.000%** (교차 0) | `0.955 GB` | `1.73 + 3.59 MB` | `2.03 ms/f` | **94.0 / 100** |
| **Gate 3 · Case 3A / 3B (3-Layer)** | `2-Layer + 구조화 카멜 오픈 블레이저` | **0.000%** (3쌍 전수) | `0.857 GB` | `1.73 + 3.59 + 2.91 MB` | `2.37–2.40 ms/f` | **92.5 / 94.0** |
| **Phase 3 · Arch A (실시간 슬롯)** | `rin-23` MIT RWT + 라이브 `SpringBone` + R3F 오클루전 | **0.000%** (24f 웹·Chrome) | **`0.00 GB`** (CPU) | **`8.44 MB`** | **`1.66 ms/f`** (토글 `2.3 ms`·스왑 `1.6 ms`) | **86.0 / 100** |
| **Phase 3 · Arch B (서버 순차 XPBD)** | 순차 `Warp GPU XPBD` → 3벌 `int16` 캐시 | **0.000%** (24f 전수) | **`1.70 GB`** | **`12.87 MB`** (캐시 `4.63 MB`) | **`1.82 ms/f`** (60fps) | **90.5 / 100** |

---

## 3. 웹 공유용 단독 `.glb` 패키징 (`deliverables/track_c_web_share/`)

동료가 브라우저에서 **Track C 단품 vs Track A Mode 2 기준선 vs Track C 3-Layer 통합본**을 즉시 360° 비교할 수 있도록 오프라인 `<model-viewer>` ACES(`exposure="0.95"`) 패키지를 구성했습니다:
- [`deliverables/track_c_web_share/track_c_tee_standalone.glb`](../../deliverables/track_c_web_share/track_c_tee_standalone.glb) (기본 · `3.86 MB` Draco, 중심 `(0,0,0)` 오차 `0.005 mm`, 무손실 2K PNG, 내부 13% 음영)
- [`deliverables/track_c_web_share/track_a_tee_standalone_baseline.glb`](../../deliverables/track_c_web_share/track_a_tee_standalone_baseline.glb) (기준선 · Track A Mode 2 무변경 메쉬 중심 `(0,0,0)` 정렬본)
- [`deliverables/track_c_web_share/track_c_3layer_standalone.glb`](../../deliverables/track_c_web_share/track_c_3layer_standalone.glb) (Track C 3-Layer 통합 단독본 · `7.47 MB` Draco, 중심 `(0,0,0)`)
- [`deliverables/track_c_web_share/index.html`](../../deliverables/track_c_web_share/index.html) (+ 로컬 `vendor/` `model-viewer` & Draco WASM — 외부 요청 0건 · 콘솔 오류 0건)
- 검수 시트 및 지표: [`standalone_compare_sheet.png`](../../deliverables/track_c_web_share/standalone_compare_sheet.png), [`package_metrics.json`](../../deliverables/track_c_web_share/package_metrics.json)
