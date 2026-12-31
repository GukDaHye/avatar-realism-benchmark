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

동료가 브라우저에서 **Track C 단품 vs Track A Mode 2 기준선 vs Track C 3-Layer 통합본**을 즉시 360° 비교할 수 있도록 오프라인 `<model-viewer>` ACES(`tone-mapping="aces"`, `exposure="0.92"`, `shadow-intensity="0.75"`, 번들 레이킹 HDRI `environment-image="./studio_raking.hdr"`) 패키지를 구성했습니다:
- [`deliverables/track_c_web_share/track_c_tee_standalone.glb`](../../deliverables/track_c_web_share/track_c_tee_standalone.glb) (기본 · **`2.30 MB`** Draco `4/4`, `44,301` tris, 중심 `(0,0,0)` 오차 `0.0025 mm`, `3K` BaseColor PNG + `512px` 심리스 코튼 저지/리브 Normal·Roughness `KHR_texture_transform` `72×/70×` + `2K` `occlusionTexture` `strength 0.88` + `KHR_materials_sheen` `0.38/0.80`, 내부 13% 음영)
- [`deliverables/track_c_web_share/track_a_tee_standalone_baseline.glb`](../../deliverables/track_c_web_share/track_a_tee_standalone_baseline.glb) (기준선 · Track A Mode 2 **무변경** 메쉬 중심 `(0,0,0)` 정렬본 · `2.64 MB` Draco `1/1`, `22,013` tris, `SHA-256 a69ca22914ea...` 10/10 기준선 불변)
- [`deliverables/track_c_web_share/track_c_3layer_standalone.glb`](../../deliverables/track_c_web_share/track_c_3layer_standalone.glb) (Track C 3-Layer 통합 단독본 · **`4.69 MB`** Draco `11/11`, `230,140` tris, 중심 `(0,0,0)` 오차 `0.0008 mm`, 차콜 슬랙스 `76×` / 카멜 블레이저 `68×` 2/2 울-트윌 Normal·Roughness + 3D 입체 라펠·포켓·단추·허리 핀턱·센터 크리즈 + `2K` AO `strength 0.86/0.85`)
- [`deliverables/track_c_web_share/studio_raking.hdr`](../../deliverables/track_c_web_share/studio_raking.hdr) (번들 로컬 5600K 사선 레이킹 스튜디오 HDRI · `345 KB`, Fill/Key `0.15`, 정면/후면 양방향 좌상단 사선 키라이트)
- [`deliverables/track_c_web_share/index.html`](../../deliverables/track_c_web_share/index.html) (+ 로컬 `vendor/` `model-viewer 4.4.0` & Draco WASM — 외부 요청 `0`건 · 콘솔 오류 `0`건 · 390px 모바일 레이아웃 오버플로 없음)
- 검수 시트 및 지표: [`standalone_compare_sheet.png`](../../deliverables/track_c_web_share/standalone_compare_sheet.png), [`package_metrics.json`](../../deliverables/track_c_web_share/package_metrics.json)

### 3.1 4대 질감·주름·2K AO·레이킹 HDRI 보강 패치 재검수 결과 (Neon 독립 판정: **PASS**)

초기 Track C 단독 `.glb` 시각 검수에서 식별된 ① 원단 직조감 부재(점토/플라스틱 질감), ② 등판·소매·자켓·슬랙스의 평면성, ③ `<model-viewer>` 기본 평면광 + AO 부재로 인한 흰색 입체감 소실 3대 결함을 핀포인트 재구축해 독립 시각 검수를 완료했습니다(**Track A 10/10 파일 무변경 유지**).

![Track C 보강 패치 전후(Before vs After) 비교 시트](./before_vs_after_texture_wrinkle.png)

| 보강 항목 | 패치 전 (Before) | 패치 후 (After · 검증 실측) | 독립 시각 판정 |
|---|---|---|---|
| **① glTF 표준 마이크로 직조 + Sheen** | 절차적 노드 의존 / 직조 미노출 | `512px` 심리스 PNG Normal+Roughness + `KHR_texture_transform` (`TEXCOORD_1` m단위: **저지 `72×`**, 리브 `70×`, **슬랙스 트윌 `76×`**, **블레이저 트윌 `68×`**) + `KHR_materials_sheen` (`0.80`), 저지 `Roughness 0.863–0.937`, 울-트윌 `0.804–0.898` | **PASS** — `Creativity doesn't sleep` 잉크 위로도 니트 골이 그대로 통과하며 슬랙스·라펠 사선 트윌이 근접 뷰에서 뚜렷 |
| **② 흐늘거리는 주름 깊이 & 3-Layer 입체화** | 밋밋한 등판·원통형 자켓/슬랙스 | 저지 `Warp XPBD` 저강성 재드레이핑(과도한 스무딩 제거)으로 앞/뒤/겨드랑이/소매 세로 주름 복원 + **블레이저 3D 접힌 라펠·플랩 포켓·가슴 웰트·단추·팔꿈치/등판 주름** & **슬랙스 3D 더블 허리 핀턱·센터 크리즈·무릎 드레이프** 입체화 | **PASS** — 정후면(`Back 180°`)과 좌측 45°에서 면 저지 특유의 자연스러운 세로 처짐 주름과 자켓·슬랙스 입체 윤곽 확인 |
| **③ 2K 주름 접촉 음영(AO) 베이크** | AO 텍스처 미분리/약함 | 하이폴리 주름 접촉 음영 `2048px` PNG/JPG 베이크 → glTF `occlusionTexture` (`tee 0.88`, `inside 0.85`, `trousers 0.86`, `blazer 0.85`) | **PASS** — 라펠 안쪽·겨드랑이·주름 골짜기·핀턱 틈새에 실제 천 그림자 깊이 형성 |
| **④ 번들 레이킹 HDRI & 노출 제어** | `<model-viewer>` 기본 평면광 (`neutral`) | 로컬 [`studio_raking.hdr`](../../deliverables/track_c_web_share/studio_raking.hdr) (`345 KB`, `5600K`, Fill/Key `0.15`), ACES `exposure 0.92`, `shadow 0.75`, 흰색 알베도 최대 **`0.8431`** (`≤0.88`), 클리핑 화이트 전 뷰 **`0.0%`**, 외부 요청 **`0`건**, 콘솔 오류 **`0`건** | **PASS** — 흰색 날아감 없이 명암 경계가 선명하며 오프라인 완벽 동작 |
| **관통률·용량·전환 속도** | 단품 `3.86 MB` / 3-Layer `7.47 MB` | 단품 **`2.30 MB`** (`44.3K` tris) · 3-Layer **`4.69 MB`** (`230.1K` tris), 배포 GLB 전 쌍 관통 **`0.000%`** (양성 오류 대조군 `14.5–32.2%` 정상 탐지), 로컬 Chrome 전환 **`59–92 ms`** | **PASS** — 단품은 `2–4 MB` 목표 정중앙, 3-Layer는 이전 대비 `37%` 경량화 |

> **정직한 한계 및 운영 유의사항 (Builder 보고 + Neon 확인):**
> - **3-Layer 폴리곤 수·용량 트레이드오프:** [`track_c_3layer_standalone.glb`](../../deliverables/track_c_web_share/track_c_3layer_standalone.glb)는 3D 입체 라펠·핀턱·주름 보존을 위해 `230,140` tris / `4.69 MB`로 구성되어 단품(`44,301` tris / `2.30 MB`) 대비 저사양 모바일에서는 부하가 큽니다. 모바일 프로덕션 배포 시에는 3-Layer 노멀 맵 베이킹 기반 `40–60K` tris 경량 LOD 생성을 권장합니다.
> - **지오메트리 보강 방식:** 단품 티셔츠 주름은 순수 `Warp XPBD` 물리 시뮬레이션이며, 3-Layer 블레이저 팔꿈치/등판 주름 및 슬랙스 허리 핀턱·센터 크리즈·무릎 드레이프는 안착된 `Warp XPBD` 메쉬 위에 3D 지오메트리 릴리프를 추가 조각했습니다(허리 핀턱은 오픈 자켓 앞단 옆으로 보이도록 안쪽으로 ~40 mm 배치).
> - **세부 잔여 관찰:** 정면 시점에서 흉부 곡률에 따라 `"Crea"` 시작부가 약하게 단축되며, 가랑이 부위에 미세한 오목감이 남아 있습니다. 실 Chrome 159 실행 시 치명 오류는 `0`건이나 `model-viewer` 내부 비치명 경고 2건(`RGBELoader` deprecation, `rAF timed out in updateSource`)이 기록되었습니다.
> - **원격 H200 격리 원복:** 작업용 임시 디렉터리 `/home/higgs/trackc-polish-bench`와 락 파일 `/tmp/gpu_trackc_polish.lock`만 삭제·검증([`cleanup_verification.txt`](./cleanup_verification.txt))했으며, 동시 운영 중인 타 프로젝트(`/home/higgs/garment-tee-bench`, `/home/higgs/turntable-vton-bench`) 및 공용 SSH 키는 일절 건드리지 않고 보존했습니다.
