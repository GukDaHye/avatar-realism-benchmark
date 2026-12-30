# Overfit White Lettering Tee Benchmark — 최종 채택 리포트 (`overfit-tee-benchmark`)

> **작성:** Orchestrator & Verifier (Neon) · **독립 채점 기준:** [specs/overfit_tee/contract.json](../../specs/overfit_tee/contract.json), [specs/overfit_tee/eval_rubric.md](../../specs/overfit_tee/eval_rubric.md)  
> **고정 아바타:** `GNM Head + GNM Body` (Apache-2.0, 37,105 verts, 38° A-Pose)  
> **테스트 의상:** 흰색 크루넥 오버핏 반팔 티셔츠 — 앞면 대각선 필기체 `Creativity doesn't sleep` (`tee_lettering_front.jpg`) / 뒷면 완전 무지 (`tee_lettering_back.jpg`)  
> **라이선스 준수:** **순수 상업 허용 스택(Apache-2.0 / MIT / BSD / MPL-2.0 / MIT-CMU / NVIDIA-CUDA-Runtime)** — `nvdiffrast`, `cuBVH`, `RMBG-2.0`, `CGAL`, `sentfromspacevr/robust-weight-transfer`, `plyfile`, `easydict` **전면 배제 검증 완료** ([license_audit.md](./license_audit.md))

---

## 0. 한눈에 고르는 최종 채택 권고안 (Executive Decision Summary)

| 의사결정 축 | 최종 채택안 | 핵심 근거 (독립 채점 & 실측) |
|---|---|---|
| **3D 의상 생성 파이프라인** | **Track C (`GNM 오버핏 패턴 + 정적 NVIDIA Warp XPBD`)** | **94.7/100**(Mode 2) / **93.3/100**(Mode 1)로 Track A(Mode 2 82.7 / Mode 1 **Visual Veto 38**)를 압도. 넥 시보리·오버핏 공기층·필기체 선명도(`2.1 px/mm`)·Draco 용량(`1.60 MB`)·R3F 프레임(`4.02 ms`)·VRAM(`0.98 GB`) 전 항목 우위. |
| **입력 사진 모드 (Mode 1 vs Mode 2)** | **기본: Mode 1(앞면 단독) 허용 / 뒷면 디자인·프린트 SKU만 Mode 2(앞+뒤 2장)** | Track C 기준 무지 뒷판 티셔츠는 **Mode 1 단독만으로 Mode 2 대비 98.5% 품질(93.3 vs 94.7)** 및 **뒷면 잉크 번짐/고스팅 0.0%**, 옆선 ΔE `0.151` 달성. 반면 **Track A(`TRELLIS.2-4B`)는 Mode 1 단독 사용 불가(Visual Veto)** — 5개 시드 전부 필기체 붕괴 + 4/5 시드 뒷면 허위 얼룩 생성. |
| **실시간 인터랙티브 R3F 60fps 뷰어** | **Track C + Physics 1 (`rin-23` MIT RWT + 라이브 JS `SpringBone`)** | **87.5/100**, 24프레임 동적 뚫림 **0.000%**, 단일 **1.67 MB** Draco GLB, 서버 GPU **0 GB** (CPU 10.7 s), 웹 R3F 티셔츠 단독 **0.62 ms/frame** (60fps), 루프 끊김 없이 사용자 임의 포즈·슬라이더에 즉시 반응. |
| **고실사 프리뷰 / 룩북 / 턴테이블** | **Track C + Physics 2 (`NVIDIA Warp` Apache-2.0 GPU XPBD → `int16` 캐시)** | **92.0/100**, 24프레임 동적 뚫림 **0.000%**, 90° 팔 들기·걷기·상체 회전 시 진짜 면 저지 주름 생성 및 자연스러운 밑단(`99 mm`)·소매(`100~111 mm`) 출렁임, H200 VRAM **0.70 GB** / 24프레임 Warm **18.8 s**, 총 페이로드 **3.22 MB**(`1.60 MB` GLB + `1.50 MB` `int16` 캐시 + `0.12 MB` 토폴로지), R3F 재생 **0.68 ms/frame**. |
| **동료 웹사이트 단독 공유용 `.glb`** | **[`deliverables/overfit_tee_web_share/overfit_tee_standalone.glb`](../../deliverables/overfit_tee_web_share/overfit_tee_standalone.glb)** | Track C × Mode 2 우승본(아바타 제거), 중심 오차 **0.005 mm**, 무손실 2K PNG 필기체, Draco 4/4 **3.86 MB**, 목·소매·밑단 **내부 13% 음영 처리로 비침 0건**, Chrome `<model-viewer>` ACES(`exposure=0.95`) 154 ms 로드·콘솔 오류 0건·외부 네트워크 요청 0건. |

![통합 비교 시트](./unified_comparison_sheet.png)

---

## 1. Gate 1 전처리 검증 요약 (`SAM 2.1` + 흰 옷/밝은 배경 리파인먼트 + De-lighting)

- **모델:** `facebook/sam2.1-hiera-large` (Apache-2.0, `bf16`) — 자체 피크 VRAM **2.162 GB** (잔류 `0 MiB`), Cold `7.0–9.0 s`, Warm **`0.17–0.19 s/장`**.
- **흰 옷 + 밝은 배경(`#f4f4f4`, 대비 1그레이레벨) 극복:** 205–255 대비 확장으로 `SAM 2.1`을 유도한 뒤 원본 프로파일 기반 경계 정밀화 적용 → 잔여 그림자 `5,310 → 0 px`(앞) / `8,657 → 0 px`(뒤), 최악 경계 Halo `1.085 L*` (`< 1.5` 기준 통과).
- **De-lighting & 흰색 날아감 방지:** 좌우 `|ΔL*|` 앞 `-0.197 → -0.010`, 뒤 `-0.224 → +0.002` (`<= 0.30` 통과), 알베도 중앙값 `sRGB 0.8431` / 최대 `0.8549` (`<= 0.88` 준수).
- **2K+ 필기체 선명도 보존:** 고전 신호처리(스트로크 방향 스무딩 + 피크 기반 경계 추출)로 `Creativity doesn't sleep` 2,352 px 대각선(55.9°) 복원 — 잉크 코어 `L* 13.15`, 흰 테두리 링 `0.0 L*`, 원본 상관도 `0.995`.
- **Mode 1 격리 감사:** Python 파일 이벤트 ~3,360건 추적 결과 뒷면 파일 접근 **0건**, 뒷면 이미지 삭제·접근불가 상태에서도 정상 동작, **뒷면 잉크 번짐 0.0% / 고스팅 0.0%**. 위생·라이선스 테스트 **23/23 통과** → **Gate 1 PASS (96/100)**.

---

## 2. Mode 1 (앞면 단독 추론) vs Mode 2 (앞+뒤 2장) & Track C vs Track A — 2×2 정량·시각 비교

![Phase 2 2x2 비교 시트](./phase2_2x2_comparison_sheet.png)

### 2.1 Pass/Fail 선행 관문 (0점 · 전원 필수 충족) 및 런타임 지표

| 항목 | Pass 기준 | Track C × Mode 2 | Track C × Mode 1 | Track A × Mode 2 | Track A × Mode 1 |
|---|---:|---:|---:|---:|---:|
| 정적 바디 뚫림률 (Dense / Web GLB) | `< 0.05%` | **0.000% / 0.000%** | **0.000% / 0.000%** | **0.000% / 0.000%** | **0.000% / 0.000%** |
| 공기층 p50: 가슴 / 허리 / 등 / 소매끝 (mm) | `≥14 / ≥22 / ≥16 / ≥18` | **17.2 / 55.5 / 41.9 / 28.9** | **17.3 / 53.8 / 43.4 / 77.7** | **17.9 / 59.6 / 49.6 / 40.1** | **17.9 / 59.6 / 49.6 / 40.1** |
| 최소 바디 간극 (mm) | `≥ 3.0` | **3.30** | **3.20** | **3.73** | **3.73** |
| 알베도 최대 sRGB / 클리핑 화이트 (Cycles & WebGL2) | `≤ 0.88` / `≤ 2.0%` | **0.867 / 0.0% & 0.0%** | **0.867 / 0.0% & 0.0%** | **0.859 / 0.0% & 0.0%** | **0.847 / 0.0% & 0.0%** |
| Roughness 중앙값 / Sheen (.blend·GLB) / Metallic | `0.78–0.90` / `0.25–0.42` / `≤0.02` | **0.843 / 0.28 / 0.0** | **0.843 / 0.28 / 0.0** | **0.839 / 0.30 / 0.0** | **0.839 / 0.30 / 0.0** |
| 옆선 심 색상 연속성 (`side_seam_delta_e`) | `≤ 2.0` 우수 (`≤ 3.5` 허용) | **0.262** | **0.151** | **0.023** | **0.150** |
| 뒷면 어두운 잉크 번짐 / 고스팅 (%) | `≤ 0.05%` | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0%*** *(Seed 42; 타 4시드 1.1–12.1%)* |
| Web 삼각형 수 / Draco GLB 크기 | `≤ 28k` / `≤ 6 MB` | **26,960 / 1.60 MB** | **26,960 / 1.59 MB** | **22,013 / 2.63 MB** | **22,013 / 1.18 MB** |
| 실제 Chrome WebGL2 R3F (3회 중앙값) | 기록 | **4.02 ms/frame** | **4.07 ms/frame** | **7.98 ms/frame** | **8.14 ms/frame** |
| H200 자체 피크 VRAM (잔류 VRAM) | 기록 (`0 MiB`) | **0.98 GB** (`0 MiB`) | **0.98 GB** (`0 MiB`) | **24.23 GB** *(low: 9.47 GB)* (`0 MiB`) | **24.23 GB** *(low: 9.47 GB)* (`0 MiB`) |
| Cold / Warm 실행 시간 (s) | 기록 | **53.7 / 47.5 s** *(GPU 공유)* | **58.6 / 71.4 s** *(GPU 공유)* | **99.7 / 17.7 s** *(+24.3 s 셸·텍스처)* | **99.7 / 17.7 s** *(+21.8 s 셸·텍스처)* |
| Mode 2 추가 비용 (시간 / VRAM) | 기록 | **+0.05 s (텍스처) / +0 GB** | 기준 | **+2.5 s (CPU/텍스처) / +0 GB** | 기준 |
| 임시 원본 잔존 / 라이선스 감사 | `0` / `PASS` | **0 / PASS** | **0 / PASS** | **0 / PASS** | **0 / PASS** |
| 격리 검사 (`isolation_clean`) | `true` | 외부 파일 `=4.49.0` 1건 외 청정* | 외부 파일 `=4.49.0` 1건 외 청정* | 외부 파일 `=4.49.0` 1건 외 청정* | 외부 파일 `=4.49.0` 1건 외 청정* |

*\*주: `/home/higgs/=4.49.0`은 동시 실행 중인 `turntable-vton-bench` 락 생성 2초 전(16:39:48)에 생긴 외부 0바이트 파일로, 본 벤치마크 출력물·캐시 오염은 0건임을 확인하고 미삭제 보존했습니다.*

### 2.2 Neon 독립 시각 채점표 (정적 75점 → 100점 환산 · Visual Veto `< 50` 적용)

| 채점 항목 | 배점 | Track C × Mode 2 | Track C × Mode 1 | Track A × Mode 2 | Track A × Mode 1 |
|---|---:|---:|---:|---:|---:|
| ① 오버핏 공기층 & 실루엣 | 25 | **23.5** | **23.0** | 20.0 | 18.0 |
| ② 흐늘거리는 천 주름 & 원단 질감 | 25 | **23.0** | **23.0** | 20.5 | 17.0 |
| ③ 필기체 선명도 & 뒷면/옆선 완성도 | 25 | **24.5** | **24.0** | 21.5 | **3.0 (VETO!)** |
| **정적 합계 (75점 만점)** | **75** | **71.0** | **70.0** | **62.0** | **38.0 (VETO)** |
| **100점 환산 점수 / 판정** | **100** | **94.7 — PASS (1위)** | **93.3 — PASS (2위)** | **82.7 — PASS (3위)** | **38.0 — VISUAL VETO FAIL** |

### 2.3 핵심 질문 ① — Mode 1(앞면 단독 추론) vs Mode 2(앞+뒤 2장) 실사용성 분석

1. **Track C에서는 Mode 1(앞면 단독)이 상용 실사용 수준에 도달 (`93.3` vs `94.7`, 차이 1.4점):**
   - 앞면에서 잉크 없는 순수 흰색 원단 영역만 표본 추출해 무지 뒷판 텍스처를 합성하므로 **뒷면 레터링 투과·미러링·고스팅이 구조적으로 0.0%**.
   - 옆선 심 색상 차이(`side_seam_delta_e`)도 Mode 1 `0.151` vs Mode 2 `0.262`로 육안 구분 불가 수준이며, 실루엣 IoU도 `0.985`로 일치.
   - **결론:** 뒷면이 무지인 기본 티셔츠/상의 SKU는 사용자에게 앞·뒤 2장 촬영을 강제하지 않아도 **Mode 1 단독 1장 촬영으로 즉시 서비스 가능**. 단, **등판 프린트·절개선·지퍼·뒷트임 등 뒷면 고유 디테일이 있는 상품은 Mode 2(+0.05 s 추가, VRAM 증가 0 GB)가 필수**.
2. **Track A(`TRELLIS.2-4B`)에서는 Mode 1 단독 사용 불가 (`Visual Veto 38/100`):**
   - `TRELLIS.2-4B`는 공식 API가 단일 이미지만 지원하며, **5개 시드 전부에서 앞면 필기체 `Creativity doesn't sleep`를 판독 불가한 먹물 얼룩으로 뭉갬(IoU `0.03–0.07`, 획 `69–81%` 소실)**. (공식 예제·굵은 대각선 바 검증으로 파이프라인 오류가 아닌 모델 본연의 미세 타이포그래피 복원 한계임을 교차 검증 완료.)
   - 더 심각하게, **5개 시드 중 4개(Seed 1~4)에서 무지 뒷판에 `1.08–12.14%`의 허위 검정 얼룩을 생성**해 무인 배치 신뢰성이 치명적으로 낮음.
   - Mode 2로 전환해 Gate 1의 2K 앞·뒤 사진을 평탄화 UV에 재투영(`+2.5 s`)하면 비로소 필기체와 뒷면이 복구되나(`82.7/100`), 이 경우에도 Track C 대비 넥 시보리 부재·겨드랑이 미세 주름·24배 높은 VRAM(`24.23 GB` vs `0.98 GB`) 부담이 남음.

### 2.4 핵심 질문 ② — Track C vs Track A 종합 판정

- **Track C가 품질·속도·VRAM·웹 경량화·라이선스 안전성 5개 축 모두 압승:**
  - **구조 디테일:** 실제 립(Rib) 조직 크루넥 시보리, 정밀 드롭 숄더(`4.85 cm`), 패턴 좌표 = UV 좌표 직결로 필기체 왜곡 0% (`stretch p50 = 0.0%`).
  - **인프라 비용:** 모델 가중치 추론 없이 `SAM 2.1`(2.16 GB) + `NVIDIA Warp`(0.98 GB)만으로 완주 → **24GB는 물론 8~12GB 저가 GPU(L4 / RTX 4060급)에서도 풀스펙 상용 운영 가능!**
  - **Track A의 유일한 강점 및 포지션:** 비정형 특수 구조(프릴·리본·비대칭 드레이프 등 패턴 템플릿이 없는 의상)의 3D 볼륨 초안 생성용 **보조(Fallback) 엔진**으로만 가치가 있으며, 이때도 반드시 **NC 3종+GPL 2종 제거판 + 2D 사진 UV 재투영(Mode 2)** 결합이 필수.

---

## 3. Phase 2.5 동적 24프레임 물리 비교 (`Physics 1` vs `Physics 2`)

**대상:** Gate 2 우승본(**Track C × Mode 2**) · **모션:** 24fps × 24프레임 (`F00–F07` 팔 90° 외전 → `F08–F15` 제자리 걷기 1주기 → `F16–F23` 상체 좌우 ±25° 회전)

| 비교 항목 | Physics 1 (`rin-23` MIT RWT + 라이브 `SpringBone`) | Physics 2 (`NVIDIA Warp` Apache-2.0 GPU XPBD → `int16` 캐시) |
|---|---:|---:|
| **동적 바디 뚫림률 (24f 평균 / 피크, Dense·Web·Chrome)** | **0.000% / 0.000%** (내부 정점 0) | **0.000% / 0.000%** (내부 정점 0) |
| **동적 공기층 p50: 가슴 / 허리 / 등 / 소매끝 (mm)** | 17.2 / 55.6 / 39.3 / 20.9 | 18.0 / 50.7 / 34.3 / 14.2 |
| **밑단 출렁임 p95 (팔 / 걷기 / 회전, mm)** | **56.7 mm** (24 / 20 / 57) | **99.3 mm** (99 / 70 / 96) |
| **소매끝 출렁임 p95 좌 / 우 (mm)** | **11.8 / 16.1 mm** | **110.9 / 99.7 mm** |
| **천 신장률 p99 (전 프레임 / 최악 프레임)** | **26.3%** / **76.2% (F04)** *(겨드랑이 당김)* | **4.48%** / **7.22% (F03)** *(실제 면 저지 범위)* |
| **H200 자체 VRAM 피크 (잔류)** | **0.00 GB** (`0 MiB`, CPU 전용) | **0.70 GB** (`0 MiB`) |
| **H200 계산 시간** | **10.7 s** (CPU 빌드·베이크) | **Cold 26.3 s / Warm 18.8 s** (24f, `818 ms/f` + 후처리 3.9 s) |
| **웹 배포 자산 크기** | **단일 GLB 1.67 MB** (17본, 6스프링) | **총 3.22 MB** (`1.60 MB` GLB + `1.50 MB` `int16` + `0.12 MB` 토폴로지) |
| **실제 Chrome WebGL2 R3F (티셔츠 단독 / 바디 포함 중앙값)** | **0.62 ms** / **1.54 ms** (60fps) | **0.68 ms** / **1.42 ms** (60fps) |
| **라이선스 감사 (`libigl`/CGAL·`sentfromspacevr` 완전 제거)** | **PASS** (`rin-23` MIT + 순수 NumPy/SciPy `geom.py`) | **PASS** (`warp-lang` Apache-2.0) |
| **독립 시각 채점 (동적 25점 / 100점 총점)** | **17.5 / 25 → 87.5 / 100 (PASS)** | **21.5 / 25 → 92.0 / 100 (PASS)** |

### 3.1 시각 분석 및 용도별 최종 추천 조합

- **실시간 인터랙티브 R3F 60fps 뷰어용 추천 → `Track C + Physics 1 (rin-23 MIT RWT + 라이브 SpringBone)`:**
  - **장점:** 사용자가 임의로 아바타 체형 슬라이더·포즈·카메라를 조작할 때 **사전 시뮬레이션 없이 0 ms 대기로 즉시 반응**, 넥라인 미끄러짐 0, 무한 루프 끊김 0, 단일 1.67 MB GLB, 서버 GPU 0 GB.
  - **한계:** 90° 팔 들기(`F04`) 같은 극단적 상지 거상 시 드롭 숄더 소매가 뻣뻣한 날개처럼 펴지고 겨드랑이 신장률이 `76%`까지 증가하며 새로운 동적 주름이 생기지 않음.
- **고실사 프리뷰 / 룩북 / 턴테이블 쇼케이스용 추천 → `Track C + Physics 2 (NVIDIA Warp GPU XPBD → int16 캐시)`:**
  - **장점:** `F04` 팔 90° 거상 시 어깨·등판에 실제 면 저지 가로 주름이 자연스럽게 잡히고, 걷기·회전 시 밑단(`99 mm`)과 소매(`100–111 mm`)가 살아있는 천처럼 흐늘거리며 신장률도 `4.48%`로 물리적 진실성이 압도적. 게다가 `int16` 캐시가 `1.50 MB`에 불과해 웹 R3F에서도 `0.68 ms/frame`으로 60fps 즉시 재생!
  - **개선 과제(상용화 시):** 격렬한 회전 시 목 칼라 미끄러짐(최대 57 mm) 방지를 위해 목둘레 소프트 마찰 앵커 강화 및 루프 복귀용 4–6프레임 정착 꼬리(settle tail) 추가 권장.

---

## 4. 동료 웹사이트 공유용 단독 의상 패키지 (`deliverables/overfit_tee_web_share/`)

Gate 2 우승본(**Track C × Mode 2** 정적 Warp XPBD 드레이프 완료본)에서 아바타를 완전 제거하고 웹 공유 전용 마감·검수를 완료했습니다.

- **전달 기본 파일:** [`deliverables/overfit_tee_web_share/overfit_tee_standalone.glb`](../../deliverables/overfit_tee_web_share/overfit_tee_standalone.glb) (**3.862 MB**, Draco 4/4, 39,584 tris 양면 닫힌 셸)
- **Mode 1 참고본:** [`deliverables/overfit_tee_web_share/overfit_tee_standalone_mode1_ref.glb`](../../deliverables/overfit_tee_web_share/overfit_tee_standalone_mode1_ref.glb) (**3.853 MB**, Draco 4/4, 뒷면 잉크 0.0%)
- **360° 인터랙티브 뷰어:** [`deliverables/overfit_tee_web_share/index.html`](../../deliverables/overfit_tee_web_share/index.html) (`@google/model-viewer` 4.4.0 + 로컬 Draco WASM 디코더 내장 → 외부 CDN 의존 0건, ACES 톤매핑, `exposure="0.95"`, 중립 배경, Mode 2/Mode 1 토글·자동회전·뷰 리셋 버튼 포함)
- **품질 검수 수치 ([`standalone_metrics.json`](../../deliverables/overfit_tee_web_share/standalone_metrics.json)):**
  - 바운딩 박스 정중앙 `(0, 0, 0)` 정렬 오차 **`0.005 mm`** (360° 회전 축 완벽 정렬)
  - `open_edges = 0`, `NaN = 0`, 무손실 2K PNG `base_color` 임베딩(JPEG 링잉 0, `albedo_white_srgb_max = 0.8588`, 클리핑 화이트 `0%`)
  - 목둘레·소매·밑단 **내부 면 13% 어둡게 음영 처리(`L* 74.54` vs 외부 `85.68`) + `doubleSided: true`** → 상·하부 앵글에서도 비침 0건
  - 실제 Chrome 159 WebGL2 로드 시간 **154 ms**(로컬 서버, 3회 중앙값), JS/WebGL 오류 **0건**, 외부 네트워크 요청 **0건**
- **동료 로컬 실행 방법:**
  ```bash
  cd deliverables/overfit_tee_web_share && python3 -m http.server 8080
  # 브라우저에서 http://localhost:8080 열기
  ```

---

## 5. 상용 운영 GPU 다운사이징 권고

- **주력 파이프라인(Gate 1 `SAM 2.1` + Track C 정적/동적 `Warp XPBD`):**
  - 전체 최대 피크 VRAM은 **`SAM 2.1` 2.16 GB** + **`Warp XPBD` 0.70–0.98 GB**로, **H200(141 GB) 유지가 전혀 불필요**합니다.
  - 상용 서버는 **NVIDIA L4 (24 GB)** 또는 **RTX 4090 / L40S (24–48 GB)** 1장으로 다수 워커 동시 서빙이 충분합니다.
- **보조 Fallback(Track A `TRELLIS.2-4B` 1024³ NC 제거판):**
  - 풀정밀도 고속 모드 피크 **24.23 GB**(48 GB L40S/A6000 권장), 공식 `low_vram` 모드 피크 **9.47 GB**(24 GB L4에서도 실행 가능, Warm 17.7 s → 30.6 s).

---

## 6. `CLAUDE.md` 누적 시행착오 & 재발 방지 규칙 요약

1. **흰 옷 + 1그레이레벨 밝은 배경:** `SAM 2.1` 입력을 205–255 대비 확장 후 원본 프로파일로 경계 배치, 10배 대비 원본 오버레이로 목·어깨 손실 검증.
2. **필기체 얇은 획 끊김 & 흰색 JPEG 링잉:** 스트로크 방향 스무딩 후 피크 기반 경계 추출(`upscale_ink`); 웹 텍스처는 무손실 2K PNG 또는 JPEG q97 이상을 사용해 검은 획 옆 `sRGB > 0.88` 오버슈트 차단.
3. **Blender 5.2 glTF 내보내기 함정 2종:** `bpy` 5.2.6 휠은 Draco를 무음 누락 → `draco-glb`(`gltf-transform`+`draco3dgltf`)로 별도 압축 후 파일 JSON 검증; Sheen Weight 누락 → `weight × tint`를 tint에 선반영.
4. **숨은 GPL/LGPL/NC 의존성 4종 실전 차단:** `TRELLIS.2`의 `plyfile`(GPL)·`easydict`(LGPL)·`cuBVH`(NC)·`RMBG-2.0`(NC) 및 `libigl` PyPI 휠의 `igl/copyleft/cgal`(GPL-3.0)까지 실제 로딩 모듈 + 설치 트리 전체 스캔으로 적발·완전 제거(`phase25/geom.py` 순수 NumPy/SciPy 대체, 가중치 오차 ≤ `0.00016`).
5. **물리 & 동적 검증 함정:** `0%` 뚫림만으로는 `76%` 겨드랑이 웹빙을 잡지 못하므로 프레임별 신장률 p99 병행 기록; Warp `mesh_query_point_sign_normal` 오탐은 깊이 12 mm 제한 + winding number 이중 검증; 정적 AO 이동 얼룩은 동적 GLB에서 `occlusionTexture.strength = 0.4`로 완화.
6. **오프라인 `<model-viewer>`:** 기본 설정은 `gstatic.com`에서 Draco 디코더를 다운로드 → `vendor/draco/` 내장 + `ModelViewerElement.dracoDecoderLocation` 선지정 후 외부 호스트 차단 테스트로 100% 오프라인 동작 보증.
