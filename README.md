# Avatar Realism & 3D Garment Conversion Benchmark

실사 3D 가상 피팅룸 구축을 위한 **2단계 자율 검증 벤치마크(End-to-End Verification Benchmark)** 저장소입니다.
모든 트랙은 **역할 분리(Orchestrator & Verifier 독립 채점 vs Builder 구현)**, **동일 ACES 2.0 (+0.75 EV) · 중립 5600K 스튜디오 HDRI · FOV 40° `/verify` 하네스**, **하위 의존성 라이선스 전수 감사** 원칙하에 검증되었습니다.

- **Part 1 — Avatar Realism Benchmark (`v1-avatar-realism-benchmark`):** 민머리 실사 GNM 얼굴 파이프라인 검증(Gate 1) 후 동일 얼굴 기반 **`Track A (GNM Body)` vs `Track B (SAM 3D Body → MHR)`** 비교 (RTX 5080 16GB)
- **Part 2 — Garment Conversion Benchmark (`garment-track-*` / `garment-phase25`):** 확정 GNM 마네킹(`37,105` 정점, Apache 2.0) 위에 2D 의상 사진 3종(블레이저·트위드 스커트·구김 셔츠)을 3D 착용 의상으로 변환하는 **`Track A (TRELLIS.2 1024³/1536³)` vs `Track B (SwiftTailor)` vs `Track C (GNM 템플릿)` vs `Track D (SAM 3D Objects)`** × **Mode 1/2** × **Phase 2.5 동적 물리** 비교 (H200 NVL 141GB)
- **Part 3 — Overfit White Lettering Tee Benchmark & Standalone Web GLB (`GukDaHye/overfit-tee-*`):** 흰 배경 위 흰색 대각선 필기체(`Creativity doesn't sleep`) 오버핏 반팔 티셔츠 1종을 대상으로 **Mode 1 vs Mode 2**, **Track C vs Track A(NC·GPL 완전 제거판)**, **Physics 1(`rin-23` MIT RWT+SpringBone) vs Physics 2(`NVIDIA Warp` GPU XPBD → `int16` 캐시, 24프레임)**, **동료 웹사이트 공유용 단독 `.glb`(`<model-viewer>` 오프라인 360°)** 검증 완료
- **Part 4 — Multi-Layer 3D Dressing & Track A vs Track C Final Adoption (`main`):** 확정 GNM 마네킹 위에 **2-Layer(빼입기 vs 넣어입기+블라우징) → 3-Layer(구조화 카멜 오픈 자켓) 순차 `NVIDIA Warp GPU XPBD` → 24프레임 동적 모션 & 웹 R3F 믹스앤매치(`Arch A` 실시간 슬롯 vs `Arch B` 서버 순차 XPBD `int16` 캐시)** 및 **Track A(고정 기준선) vs Track C 정면 비교·단독 웹 비교 패키지**까지 End-to-End 완료

---

## 최종 핵심 채택 아키텍처 (Executive Summary)

| 레이어 | 최종 채택 기술 | 핵심 근거 |
|---|---|---|
| **3D 아바타 런타임 (얼굴 + 바디)** | **`GNM Head + GNM Body` (Track A)** + *(선택)* `SAM 3D Body` 체형 치수 추정기 | 순수 **Apache 2.0**, 경량 단일 메쉬(`37,105` 정점, 목 틈새 `0.0 mm`, `ΔE2000 0.871`), 슬림 체형 정합 우위. 전신 사진 자동 체형 입력이 필요할 때만 서버 뒤단에서 `SAM 3D Body`로 치수만 3초 추출 → GNM Body 슬라이더 매핑 |
| **2D → 3D 의상 변환 주력** | **`SAM 2.1` (Apache-2.0) + `Track C (GNM 표준 템플릿, 자동 2D 키포인트 확장)`** | 전 트랙 최고 품질(**Mode 1 `93/100` · Mode 2 `96/100`**), 변환 VRAM **`0.0 GB`**, 뚫림 `0.0%`, 순수 **Apache-2.0/MIT/BSD**. 비정형 예외 카테고리만 **`TRELLIS.2 1024³ low_vram` (`nvdiffrast`/`cuBVH`/`RMBG-2.0` 제거)** 폴백 |
| **촬영 UX (Mode 1 vs Mode 2)** | **앞면 1장 필수 + 뒷면 선택(Optional Add-on)** | 전 모델 네이티브 멀티뷰 미지원. 뒷트임·지퍼·어깨 요크 의상에서 CPU `+1~4s / +0 GB VRAM`으로 180° 뒷면 사실감 뚜렷이 향상(+2~3점) |
| **동적 모션 — 실시간 R3F 60fps 뷰어** | **`Track C` + `MIT RWT (rin-23)` + `SpringBone`** | 의상당 **`1.7~2.7 MB`** 스키닝 GLB (`70~80` 본, 추정 `~0.3 ms/frame`, 뚫림 `0.000%`). *(주의: `sentfromspacevr` GPL-3.0 금지 → 원저자 `rin-23` MIT 교체 필수)* |
| **동적 모션 — 고실사 프리뷰 / 룩북** | **`Track C (Mode 2)` + `NVIDIA Warp GPU XPBD` (Apache-2.0)** | H200 VRAM **`0.68 GB`**, 24프레임 Warm **`6.3~7.4초`**, 동적 뚫림 `≤0.032%`, 스커트 직물 신장률 **`173.5% → 8.5%`** 해소, `int16` 캐시 `2.7~3.3 MB` |
| **상용 운영 권장 GPU** | **24 GB GPU 1장 (L4 / RTX 4090) ~ 48 GB (L40S)** | **H200(141 GB) 불필요!** 주력 전체(`SAM 2.1` + `Track C` + `Warp XPBD` + Cycles) 동시 상주 `< 12 GB`; `TRELLIS.2 1024³` 폴백 포함 시에도 `low_vram` **`11.96 GB`** (상주 48 GB)로 다운사이징 가능 |

---

## Part 1. Avatar Realism Benchmark (`GNM Head + Body` vs `SAM 3D Body → MHR`)

> 상세 리포트: [`reports/final_comparison.md`](reports/final_comparison.md) · 피부 명세: [`specs/skin_spec.json`](specs/skin_spec.json)

![Avatar Phase 3 Final Comparison Sheet](reports/final_comparison_sheet.png)

### 1.1 Gate 1 (민머리 실사 GNM 얼굴) & Gate 2 (Track A vs Track B) 정량·채점 비교

| 비교 항목 | Gate 1 (민머리 GNM 얼굴) | Track A (`GNM Head + GNM Body`) | Track B (`GNM Head + SAM 3D Body → MHR`) |
|---|---:|---:|---:|
| **독립 채점 총점 (치명 결함 0건)** | **93 / 100 (PASS)** | **92 / 100 (PASS)** | **90 / 100 (PASS)** |
| **얼굴 실사감 / Gate 1 보존** | 오른쪽 볼 점 100%(`L* 45.45`), 볼 좌우 `ΔL* 19.91 → 0.02`, PBR `20/20` | Gate 1 대비 `ΔE76 0.12~0.47` (`0 px` 편차) | Gate 1 대비 `ΔE76 0.21~0.51` (`0 px` 편차) |
| **목 결합 틈새 / 피부톤 연속성** | — | **`0.0 mm`** (공유 토폴로지) / `ΔE2000 0.871` | **`0.0 mm`** (링 용접) / `ΔE2000 0.402~0.553` |
| **체형 실루엣 (`fitted` 기준)** | — | `164.6 cm · 57.2 L · 힙 97.4 cm` (사진 슬림 체형에 근접) | `167.0 cm · 64.5 L · 힙 105.4 cm` (하체 다소 과대 추정) |
| **의상 부피 왜곡 (`fitted` vs `loose`)** | — | 0% (슬라이더 입력) | 어깨 `+0.7%`, 가슴 `+3.6%`, **허리 `+4.5%`**, 힙 `+1.4%`, **부피 `+4.5%`**, **Chamfer `1.88 mm`** (p95 `4.63 mm`) |
| **16GB 피크 VRAM (전체 / 자체)** | `9.441 GB` / `4.64 GB` | **`6.592 GB` / `4.70 GB`** (잔류 `0 MiB`) | **`6.775 GB` / `3.93 GB`** 추론 (잔류 `0 MiB`) |
| **추론 / 피팅 시간** | 피팅 `72.5s` + 세그 `10.2s` | 사진 분석+슬라이더 피팅 **`17.1s`** | **SAM 3D Body 추론 `2.8~3.0s`** (+로드 `13~15s`) |
| **메쉬 규모** | `17,821` verts / `35,324` tris | **`37,105` verts / `74,000` tris** | `141,269` verts / `282,140` tris (**3.8배**) |
| **상업 라이선스** | **Apache 2.0** | **Apache 2.0** | 커스텀 **SAM License** (주의: `MoGe-2`는 `CC BY-NC-SA 4.0` 비상업 전환 → 미사용 필수) |

<details>
<summary>Gate 1 셀카 vs 렌더 & Track B 헐렁한 옷 체형 왜곡 히트맵 보기</summary>

![Gate 1 Selfie vs Render](reports/images/selfie_vs_render.png)
![Track B Fitted vs Loose Distortion](reports/images/fitted_vs_loose_distortion.png)

</details>

### 1.2 Part 1 핵심 분석
- **피부 실사화 기준 검증:** `아바타 피부 표현 단계` 기준(피부결·점·혈색·수분 윤기·솜털 유지 / 톤 균일도·홍조·다크서클·큰 모공·주름 10~15% 정돈 / 여드름·각질·수염 기본 끔)을 4K 알베도 + 10종 요소 마스크 + 1K 마이크로 노멀 타일 + Random Walk SSS + Fuzz/Sheen(`0.20 / 0.62`) + 각막 Clearcoat(`0.95 / 0.02`)로 구현해 도자기·플라스틱 광택을 제거했습니다.
- **왜 MHR 메쉬 대신 GNM Body 슬라이더인가:** SAM 3D Body(MHR)는 오버사이즈 블레이저에서도 `Chamfer 1.88 mm`로 체형 복원력이 우수하지만, 메쉬가 3.8배 무겁고(`141K` vs `37K`) 매번 이종 토폴로지 목 용접이 필요합니다. **런타임 아바타는 `GNM Body`(Track A)로 고정하고, 전신 사진 1장 자동 입력 UX가 필요할 때만 뒤단에서 `SAM 3D Body`로 치수를 3초 추출해 GNM 슬라이더에 매핑**하는 것이 최적입니다.

---

## Part 2. Garment Conversion Benchmark (H200 풀스펙 3+1 트랙 · Mode 1/2 · Phase 2.5 동적 물리)

> 상세 리포트: [`reports/final_garment_comparison.md`](reports/final_garment_comparison.md) · 라이선스 감사: [`reports/license_audit.md`](reports/license_audit.md) · 의상 규격: [`specs/garment_contract.json`](specs/garment_contract.json)

![Garment Phase 3 Final Comparison Sheet](reports/final_garment_comparison_sheet.png)

### 2.1 Gate 1 (공통 2D 전처리 + `fit_garment.py`): **94 / 100 (PASS)**
- `SAM 2.1 hiera-large` (Apache 2.0): Cold `4.055s`, Warm `0.0253s/장`, VRAM `2.204 GB` (잔류 `0 MiB`). 앞·뒤 6장 옷걸이·벽고리·마룻바닥 제거, De-lighting 좌우 편차 `ΔL* ≤ 0.30`, 트위드 고주파 `97.5%` 보존.
- `fit_garment.py`: 3슬롯 더미 기본/최대 체형(`+18%` 부피 / `+10%` 어깨) 뚫림 **`0.0%`**, 웹 경량 면수 `≤ 24.2K`, 보안 임시파일 잔존 `0건` (테스트 36/36 통과).

### 2.2 Gate 2 — Track A (`1024³` vs `1536³`) / B / C / D 정량 비교표

| 비교 항목 | Track A (`TRELLIS.2 1024³`) | Track A (`TRELLIS.2 1536³`) | Track B (`SwiftTailor`) | Track C (`GNM 템플릿`) | Track D (`SAM 3D Objects`, 대조군) |
|---|---|---|---|---|---|
| **독립 채점 (Mode 1 / Mode 2)** | **74** / (1536 기준) | **77 / 79** | **81 / 84** | **93 / 96** | 73 / 75 |
| **자동화 수준** | **100% 제로샷 자동** | **100% 제로샷 자동** | 반자동 (텍스트 힌트 + 상의 기장 보정) | 반자동 (사진 내부 랜드마크 수동) | **100% 제로샷 자동** (납작 솔리드 개방 후처리) |
| **피크 VRAM (기본 / `low_vram`)** | `25.52 GB` / **`11.96 GB`** | `43.37 GB` / **`27.08 GB`** | **`8.38 ~ 8.88 GB`** | **`0.00 GB`** (CPU 전용) | `21.47 ~ 21.91 GB` |
| **Cold / Warm 시간 (초)** | `81.1s` / `6.6~15.5s` (평균 `11.4s`) | `120.4s` / `14.5~54.7s` (평균 `34.0s`) | `16.3~24.4s` / **`4.8~7.7s`** | `20.2~28.5s` / `18.1~27.3s` | `26.1~29.6s` / **`4.1~4.2s`** |
| **원시 → 웹 면수 (≤25K)** | `4.2~15.3M` → `24.0~24.1K` | `9.9~33.6M` → `23.9~24.2K` | `165~260K` → `23.8~24.0K` | `23.8~42.1K` → `20.9~24.4K` | `350~411K` → `23.9~24.3K` |
| **기본 / 최대 체형 뚫림률 (<0.3%)** | `0.000~0.065%` / `0.000%` | **`0.000%` / `0.000%`** | **`0.000%` / `0.000%`** | **`0.000%` / `0.000%`** | **`0.000%` / `0.000%`** |
| **옆선 `ΔE2000` (M1 / M2)** | `1.24~1.95` / — | **`0.24~1.01` / `0.30~1.99`** | `1.40~3.50` / `1.86~3.32` | `1.39~1.88` / `1.76~2.33` | `1.53~4.60` / `1.52~4.94` |
| **원단 PBR (Roughness / Sheen)** | `0.81~0.88` / `0.42~0.58` | `0.81~0.88` / `0.42~0.58` | `0.81~0.88` / `0.42~0.58` | `0.81~0.88` / `0.42~0.58` | `0.81~0.88` / `0.42~0.58` |
| **상업 라이선스 위험도** | **중간** (`MIT`+`DINOv3`; **`nvdiffrast`·`cuBVH` 배제 실증!**) | **중간** (좌동) | **높음** (`CGAL` GPL-3.0 교체 필수) | **낮음 (최적)** (순수 Apache-2.0/MIT/BSD) | **높음** (SAM 커스텀 + Inria NC 임포트 + GPLv3) |

### 2.3 테스트 사진 3종별 승패 & Mode 1 vs Mode 2 분석
- **구조 복잡 상의 (블레이저):** **Track C 압승** (3D 노치드 라펠·단추·플랩 포켓·뒷트임 완벽 재현). Track A(`1536³`)는 제로샷 라펠 복원은 성공했으나 엣지가 톱니처럼 거칠고 뒷단 역V 벌어짐·뒷포켓 환각 발생. Track B는 패턴 문법 한계로 U넥 붕괴.
- **원단 질감 하의 (트위드 스커트):** **Track C 1위 · Track B 2위(박빙)** — Track B는 스커트에서 이미지+스케일만으로 6/6 성공하며 하의 자동화 강점 입증. Track A는 A라인 변형+하운드투스 뭉개짐+뒷면 리본 환각, Track D는 정면 패턴 소실.
- **현실 실내광·구김 상의 (바닥 셔츠):** **Track C 압승** (접힌 카라·플래킷·포켓·어깨 요크·박스 플리츠). Track A/D는 카라 형상은 잡았으나 찢김/접힘 플랩 잔존, Track B는 라운드넥으로 단순화.
- **Mode 1 vs Mode 2:** 네이티브 멀티뷰 지원 모델 없음(전 트랙 `false`). Mode 2(뒷면 SAM 2 분리+De-lighting+뒷판 UV/PBR 투영) 적용 시 CPU **`+0.8~4.0s` / ΔVRAM `0 GB`**(Track C/B/D 기준)로 뒷트임·히든 지퍼·어깨 요크·박스 플리츠를 선명히 복원해 전 트랙 **+2~3점** 상승.

### 2.4 Phase 2.5 — 오버핏 공기층 및 동적 모션 (`RWT + SpringBone` vs `NVIDIA Warp GPU XPBD`)

상위 2개 트랙(**Track C · Track B Mode 2**, 6벌)을 대상으로 **어깨/목/허리만 4 mm 고정 + 여유부 `14.8~32.5 mm` 공기층 보존** 상태로 **24프레임 모션(F00~11 팔 +45° 들기 · F12~23 제자리 걷기)**을 비교 검증했습니다.

| 대표 의상 (Track C Mode 2) | 방식 | 공기층 (고정 / 여유 p50 mm) | 24f 동적 뚫림 (평균 / 피크 %) | 밑단 스윙 | 직물 신장 p99 (평균 / 최악) | H200 시간 (Cold / Warm) | 피크 VRAM | R3F 웹 페이로드 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **블레이저** | RWT + SpringBone | `4.2` / `16.4` | `0.000 / 0.000` | `18 mm` | `17.0 / 85.5%` | `7.9 / 6.4 s` | `0.00 GB` | GLB **`1.73 MB`**, 70본 |
| **블레이저** | **Warp GPU XPBD** | `4.2` / `16.3` | **`0.000 / 0.000`** | **`66 mm`** | **`4.0 / 12.5%`** | `19.0 / 7.4 s` | **`0.68 GB`** | int16 `3.28 MB` / Morph `9.77 MB` |
| **스커트** | RWT + SpringBone | `4.0` / `32.5` | `0.000 / 0.000` | `248 mm` (푸시) | `55.6 / 173.5%` | `6.9 / 5.5 s` | `0.00 GB` | GLB **`2.71 MB`**, 80본 |
| **스커트** | **Warp GPU XPBD** | `4.0` / `31.8` | **`0.001 / 0.032`** | **`218 mm`** | **`2.0 / 8.5%`** | `16.4 / 6.3 s` | **`0.68 GB`** | int16 `2.74 MB` / Morph `9.43 MB` |
| **셔츠** | RWT + SpringBone | `4.1` / `14.8` | `0.000 / 0.000` | `22 mm` | `22.0 / 127.0%` | `7.2 / 5.8 s` | `0.00 GB` | GLB **`1.83 MB`**, 70본 |
| **셔츠** | **Warp GPU XPBD** | `4.1` / `15.0` | **`0.000 / 0.000`** | **`44 mm`** | **`3.5 / 12.9%`** | `18.6 / 7.3 s` | **`0.68 GB`** | int16 `2.76 MB` / Morph `8.61 MB` |

<details>
<summary>Phase 2.5 동적 모션 비교 시트 보기 (Track C 스커트 · 블레이저: RWT vs NVIDIA Warp GPU XPBD)</summary>

![Phase 2.5 Track C Skirt Dynamic Sheet](reports/images/track_c_skirt_dynamic_sheet.png)
![Phase 2.5 Track C Blazer Dynamic Sheet](reports/images/track_c_blazer_dynamic_sheet.png)

</details>

---

## Part 3. Overfit White Lettering Tee Benchmark & Standalone Web GLB (`overfit-tee-benchmark`)

> 상세 리포트: [`reports/overfit_tee/final_comparison.md`](reports/overfit_tee/final_comparison.md) · 라이선스 감사: [`reports/overfit_tee/license_audit.md`](reports/overfit_tee/license_audit.md) · 계약/루브릭: [`specs/overfit_tee/contract.json`](specs/overfit_tee/contract.json), [`specs/overfit_tee/eval_rubric.md`](specs/overfit_tee/eval_rubric.md) · 동료 웹 공유 패키지: [`deliverables/overfit_tee_web_share/`](deliverables/overfit_tee_web_share/)

### 3.1 실험 설계 및 핵심 검증 목표
기존 확정 GNM 마네킹 위에 **극한 난이도 신규 의상 1종(밝은 `#f4f4f4` 배경 위 흰색 크루넥 오버핏 반팔 티셔츠 · 앞면 대각선 검은 필기체 `Creativity doesn't sleep` · 뒷면 완전 무지)**을 적용해 다음 4가지를 독립 검증했습니다.
1. **흰 옷 + 밝은 배경 경계 보존 & 흰색 노출 제어:** `SAM 2.1` + 경계 리파인먼트(잔여 그림자 0 px), 알베도 상한 `sRGB ≤ 0.88` + ACES 2.0 소프트 키 라이트로 **흰색 날아감(클리핑 화이트 `0%`) 없이 세로 드레이프 주름 보존**.
2. **2×2 공정 비교 (`Track C` vs `Track A` × `Mode 1` vs `Mode 2`):** 앞면 1장만으로 무지 뒷판을 추론하는 Mode 1의 실사용 가능성과 Mode 2(앞+뒤 2장) 추가 이득을 동일 조건(Cycles 6뷰 + 실제 Headless Chrome WebGL2 React Three Fiber 3뷰)으로 채점.
3. **24프레임 복합 동적 모션 (`Physics 1` vs `Physics 2`):** 팔 90° 외전(`F00–07`) + 제자리 걷기 1주기(`F08–15`) + 상체 좌우 ±25° 회전(`F16–23`)에서 **`rin-23` MIT RWT + 라이브 JS `SpringBone`** vs **`NVIDIA Warp` GPU XPBD → `int16` 버텍스 캐시** 비교(동적 뚫림 `< 0.05%` 관문).
4. **동료 웹사이트 공유용 단독 `.glb` 패키징:** 아바타를 제거한 단독 의상 Draco `.glb`(중심 `(0,0,0)` 정렬, 2K 무손실 PNG 필기체, 내부 음영 비침 방지) + 오프라인 `<model-viewer>` 360° 뷰어 검증.

![Overfit Tee Phase 2 2x2 Comparison Sheet](reports/overfit_tee/phase2_2x2_comparison_sheet.png)

### 3.2 Phase 2 (Gate 2) — 2×2 정량·시각 채점표 (Pass/Fail 선행 관문 + 100점 시각 채점 + Visual Veto)

| 비교 항목 | Pass 기준 | Track C × Mode 2 | Track C × Mode 1 | Track A × Mode 2 | Track A × Mode 1 |
|---|---:|---:|---:|---:|---:|
| **독립 시각 채점 (100점 환산)** | `≥ 80` (Veto `< 50`) | **94.7 — PASS (1위)** | **93.3 — PASS (2위)** | **82.7 — PASS (3위)** | **38.0 — VISUAL VETO FAIL** |
| **정적 바디 뚫림률 (Dense / Web GLB)** | `< 0.05%` | **0.000% / 0.000%** | **0.000% / 0.000%** | **0.000% / 0.000%** | **0.000% / 0.000%** |
| **공기층 p50: 가슴 / 허리 / 등 / 소매끝 (mm)** | `≥14/22/16/18` | **17.2 / 55.5 / 41.9 / 28.9** | **17.3 / 53.8 / 43.4 / 77.7** | **17.9 / 59.6 / 49.6 / 40.1** | **17.9 / 59.6 / 49.6 / 40.1** |
| **알베도 최대 sRGB / 클리핑 화이트** | `≤ 0.88` / `≤ 2.0%` | **0.867 / 0.0%** | **0.867 / 0.0%** | **0.859 / 0.0%** | **0.847 / 0.0%** |
| **옆선 심 연속성 (`side_seam_delta_e`)** | `≤ 2.0` 우수 | **0.262** | **0.151** | **0.023** | **0.150** |
| **뒷면 잉크 번짐 / 고스팅 (%)** | `≤ 0.05%` | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0% / 0.0%** | **0.0%*** *(Seed 42; 타 4시드 1.1–12.1%)* |
| **Web 삼각형 / Draco GLB 크기** | `≤ 28K` / `≤ 6 MB` | **26,960 / 1.60 MB** | **26,960 / 1.59 MB** | **22,013 / 2.63 MB** | **22,013 / 1.18 MB** |
| **실제 Chrome WebGL2 R3F (3회 중앙값)** | 기록 | **4.02 ms/frame** | **4.07 ms/frame** | **7.98 ms/frame** | **8.14 ms/frame** |
| **H200 자체 피크 VRAM (잔류)** | 기록 (`0 MiB`) | **0.98 GB** (`0 MiB`) | **0.98 GB** (`0 MiB`) | **24.23 GB** *(low 9.47 GB)* | **24.23 GB** *(low 9.47 GB)* |
| **순수 상업 라이선스 감사** | `PASS` | **PASS** (Apache/MIT/BSD) | **PASS** | **PASS** (NC 3종+GPL 2종 제거) | **PASS** |

#### 주요 시각 관찰 결과 (Mode 1 vs Mode 2 & Track C vs Track A)
- **Track C Mode 1의 실용성 입증 (`93.3` vs `94.7`):** 앞면의 잉크 없는 흰 원단 패치에서만 무지 뒷판을 합성해 뒷면 레터링 번짐·미러링·고스팅이 구조적으로 **`0.0%`**, 옆선 `ΔE2000 0.151`, 실루엣 IoU `0.985`를 기록했습니다. 무지 뒷판 기본 티셔츠는 앞면 1장만으로 Mode 2의 98.5% 품질을 달성하며, 뒷면 프린트·절개 SKU에만 Mode 2(`+0.05 s`, `+0 GB VRAM`)를 요구하는 전략이 최적입니다.
- **Track A (`TRELLIS.2-4B`) Mode 1의 본질적 한계 (Visual Veto `38/100`):** 공식 단일 이미지 추론을 5개 시드로 검증한 결과, **5개 시드 전부에서 앞면 대각선 필기체가 판독 불가한 먹물 얼룩으로 뭉개졌으며(IoU `0.03–0.07`, 획 `69–81%` 소실)**, **5개 중 4개 시드(Seed 1~4)에서 무지 뒷판에 `1.08–12.14%`의 허위 검정 얼룩을 환각**했습니다. (공식 예제·굵은 대각선 바 교차 검증으로 파이프라인 버그가 아닌 3D 잠재 텍스처 디코더의 미세 타이포그래피 한계임을 확인.) Mode 2로 2K 사진을 평탄화 UV에 재투영(`+2.5 s`)해야 비로소 필기체가 살아나지만(`82.7/100`), 넥 시보리 부재·겨드랑이 미세 주름·24배 높은 VRAM 부담이 남습니다.

### 3.3 Phase 2.5 — 24프레임 복합 동적 모션 비교 (`Physics 1` vs `Physics 2`, Track C Mode 2 기준)

| 비교 항목 | Physics 1 (`rin-23` MIT RWT + 라이브 `SpringBone`) | Physics 2 (`NVIDIA Warp` GPU XPBD → `int16` 캐시) |
|---|---:|---:|
| **독립 시각 채점 (동적 25점 / 100점 총점)** | **17.5 / 25 → 87.5 / 100 (PASS)** | **21.5 / 25 → 92.0 / 100 (PASS)** |
| **24f 동적 뚫림률 (평균 / 피크, Dense·Web·Chrome)** | **0.000% / 0.000%** (내부 정점 0) | **0.000% / 0.000%** (내부 정점 0) |
| **밑단 / 소매끝 출렁임 p95 (mm)** | `56.7 mm` / `11.8 · 16.1 mm` | **`99.3 mm`** / **`110.9 · 99.7 mm`** |
| **천 신장률 p99 (전 프레임 / 최악 프레임)** | `26.3%` / `76.2% (F04 겨드랑이 당김)` | **`4.48%`** / **`7.22% (F03)`** |
| **H200 VRAM / 계산 시간** | **`0.00 GB`** / CPU **`10.7 s`** | **`0.70 GB`** / Cold `26.3 s` · Warm **`18.8 s`** (24f) |
| **웹 배포 페이로드** | **단일 GLB `1.67 MB`** (17본, 6스프링) | **총 `3.22 MB`** (`1.60 MB` GLB + `1.50 MB` `int16` + `0.12 MB` 토폴로지) |
| **실제 Chrome WebGL2 R3F (티셔츠 단독 / 바디 포함)** | **`0.62 ms`** / `1.54 ms` (60fps) | **`0.68 ms`** / `1.42 ms` (60fps) |
| **관찰된 장단점** | 넥라인 고정·무한 루프 끊김 0·임의 포즈 즉시 대응 / 단 F04 팔 90° 거상 시 소매가 뻣뻣한 날개처럼 펴지고 새 주름 미생성 | F04 어깨·등판 가로 주름과 걷기·회전 시 실제 면 저지 출렁임 구현 / 단 격렬 회전 시 넥라인 최대 57 mm 미끄러짐·루프 경계 55 mm 점프(settle tail로 보완 가능) |
| **용도별 최종 추천** | **실시간 인터랙티브 R3F 60fps 뷰어** | **고실사 룩북 · 턴테이블 · 프리뷰** |

### 3.4 Phase 3 — 동료 웹사이트 공유용 단독 의상 패키지 (`deliverables/overfit_tee_web_share/`)
- **전달 기본 파일:** [`overfit_tee_standalone.glb`](deliverables/overfit_tee_web_share/overfit_tee_standalone.glb) (`3.862 MB`, Track C × Mode 2 우승본) · **Mode 1 참고본:** [`overfit_tee_standalone_mode1_ref.glb`](deliverables/overfit_tee_web_share/overfit_tee_standalone_mode1_ref.glb) (`3.853 MB`)
- **마감 검수 ([`standalone_metrics.json`](deliverables/overfit_tee_web_share/standalone_metrics.json)):** 바운딩 박스 중심 `(0, 0, 0)` 오차 **`0.005 mm`**, Draco `4/4`, 무손실 2K PNG `base_color`(`albedo_white_srgb_max 0.8588`, 클리핑 화이트 `0%`), 목·소매·밑단 **내부 13% 어두운 음영 처리(`L* 74.54` vs 외부 `85.68`, `open_edges 0`, `doubleSided: true`)**, 로컬 `model-viewer 4.4.0` + `Draco WASM` 내장으로 **외부 네트워크 요청 0건 · 콘솔 오류 0건 · 로드 154 ms** 검증 완료.

<details>
<summary>Part 3 통합 시트 · Phase 2.5 동적 스트립(Cycles & WebGL2 R3F) · 단독 &lt;model-viewer&gt; 검수 시트 보기</summary>

![Standalone Model Viewer Preview](deliverables/overfit_tee_web_share/standalone_web_preview_sheet.png)
![Phase 2.5 Cycles Dynamic Strip](reports/overfit_tee/physics1_vs_physics2_cycles_strip.png)
![Phase 2.5 WebGL2 R3F Dynamic Strip](reports/overfit_tee/physics1_vs_physics2_r3f_strip.png)
![Overfit Tee Unified Overview](reports/overfit_tee/unified_comparison_sheet.png)

</details>

---

## Part 4. Multi-Layer 3D Dressing (`multi-layer-benchmark`) & Track A vs Track C 정면 비교

> 멀티 레이어 리포트: [`reports/multi_layer/final_comparison.md`](reports/multi_layer/final_comparison.md) · 라이선스 감사: [`reports/multi_layer/license_audit.md`](reports/multi_layer/license_audit.md) · 웹 R3F 믹스앤매치 공유 패키지: [`deliverables/multi_layer_web_share/`](deliverables/multi_layer_web_share/)  
> Track A(기준선) vs Track C 정면 비교 리포트: [`reports/track_a_vs_track_c/final_comparison.md`](reports/track_a_vs_track_c/final_comparison.md) · 단독 `<model-viewer>` 비교 패키지: [`deliverables/track_c_web_share/`](deliverables/track_c_web_share/)

### 4.1 3-Layer 순차 XPBD 착장 (빼입기 vs 넣어입기 → 오픈 자켓) & 24프레임 웹 R3F 아키텍처 비교
확정 GNM 마네킹 위에 **흰 오버핏 면 저지 티셔츠 + 차콜 와이드 플리츠 슬랙스 + 카멜 구조화 오픈 블레이저(Mode 2 앞·뒤 6장)**를 순차 안착하고 24프레임(팔 90° 외전 + 걷기 1주기 + 상체 ±25° 회전)에서 실시간 믹스앤매치(`Arch A`) vs 서버 순차 XPBD(`Arch B`)를 검증했습니다.

| 검증 단계 | 구성 | 바디·전 레이어 관통률 | H200 자체 VRAM | 웹 GLB / 캐시 | Chrome WebGL2 R3F | 독립 채점 |
|---|---|---:|---:|---|---:|---:|
| **Gate 1 (전처리 6장)** | `SAM 2.1` + 오픈 자켓 개방 마스크(`14.99%`) + 3소재 강성 프리셋 | — | `2.164 GB` | — | — | **96 / 100 PASS** |
| **Gate 2 · Case 2A / 2B** | 2-Layer 빼입기(`Body→Bottom→Top`) vs 넣어입기(`Body→Top→Bottom` + 블라우징 + `-3 mm` Push-in) | **0.000%** (교차 0) | `0.955 GB` | `1.73 + 3.59 MB` | `2.03–2.15 ms/f` | **93.0 / 94.0 PASS** |
| **Gate 3 · Case 3A / 3B** | 3-Layer 오픈 카멜 블레이저(패드 어깨·노치드 라펠·토프 새틴 안감·뒷트임) | **0.000%** (3쌍 전수) | `0.857 GB` | `1.73 + 3.59 + 2.91 MB` | `2.37–2.40 ms/f` | **92.5 / 94.0 PASS** |
| **Phase 3 · Arch A** | 실시간 슬롯 믹스앤매치 (`rin-23` MIT RWT + 라이브 `SpringBone` + R3F 런타임 오클루전 마스크) | **0.000%** (24f 웹·Chrome) | **`0.00 GB`** (CPU `59.5s`) | **`8.44 MB`** | **`1.66 ms/f`** (토글 `2.3ms`·스왑 `1.6ms`) | **86.0 / 100 PASS** |
| **Phase 3 · Arch B** | 하이브리드 서버 순차 `NVIDIA Warp GPU XPBD` → 3벌 `int16` 버텍스 캐시 | **0.000%** (24f 전수) | **`1.70 GB`** (Warm `151.8s`) | **`12.87 MB`** (캐시 `4.63 MB`) | **`1.82 ms/f`** (60fps) | **90.5 / 100 PASS** |

- **프로덕션 하이브리드 2단 채택안:** 브라우징·즉석 갈아입히기 단계는 **Arch A**(0대기 `1.6–2.8 ms` 토글/스왑, 서버 GPU `0 GB`, 60fps)로 서빙하고, 코디 확정 후 고실사 룩북·워킹 프리뷰만 백그라운드 GPU(24 GB L4/4090 충분)에서 **Arch B** `int16` 캐시로 비동기 업그레이드하는 구조를 권고합니다.
- **Track A(고정 기준선, SHA-256 10/10 불변) vs Track C 정면 비교 결론:** 단품 웹 뷰어(Track C Mode 2 **`94.7`** / Mode 1 **`93.3`** vs Track A Mode 2 `82.7` / Mode 1 **`38.0 Visual Veto`**)와 멀티 레이어 실시간 피팅룸(Track C `90.5–94.0`, Track A 불가) 모두 **Track C 압승** (VRAM **24.6배 절감**, R3F **2배 고속**, 게이트 모델 `DINOv3` 없이 **100% 공개 Apache-2.0/MIT/BSD**, 44,135 파일 스캔 금지 패키지 0건).

<details>
<summary>Part 4 멀티 레이어 비교 시트 · 24f Arch A/B 스트립 · Track A vs Track C 정면 비교 & 단독 &lt;model-viewer&gt; 시트 보기</summary>

![Track A vs Track C Standalone Model Viewer Comparison](deliverables/track_c_web_share/standalone_compare_sheet.png)
![Gate 3 3-Layer Open Jacket Sheet](reports/multi_layer/gate3_3layer_sheet.png)
![Phase 3 Arch A vs Arch B Cycles Dynamic Strip](reports/multi_layer/arch_a_vs_arch_b_cycles_strip.png)
![Phase 3 Arch A vs Arch B WebGL2 R3F Strip](reports/multi_layer/arch_a_vs_arch_b_r3f_strip.png)
![Multi-Layer Web Share Interactive Preview](deliverables/multi_layer_web_share/multi_layer_web_preview_sheet.png)

</details>

---

## 주요 시행착오 및 재발 방지 기록 (Troubleshooting & Lessons Learned · [`CLAUDE.md`](CLAUDE.md))

전 단계(Part 1~3)에서 실제 부딪혀 원인을 규명하고 코드·테스트로 영구 봉쇄한 핵심 시행착오입니다.

| 영역 | 발생 결함 (증상) | 근본 원인 | 재발 방지 규칙 (적용 완료) |
|---|---|---|---|
| **세그멘테이션** | 흰 티셔츠의 목·어깨 경계가 깎이거나 8px 계단처럼 울렁임 | 배경(`239`)과 옷의 밝기 차가 1그레이레벨에 불과하고 JPEG 8px 블록 노이즈 존재 | `SAM 2.1` 입력을 205–255 대비 확장 후 원본 프로파일로 경계 배치 + 저차 곡선 피팅; 10배 대비 원본 오버레이로 육안 검수 |
| **타이포그래피 & 흰색 노출** | 얇은 필기체 획이 점선처럼 끊기고, 웹 GLB에서만 알베도가 `sRGB 0.918`(>0.88)로 초과 | 픽셀 미만 얇은 획의 위상 변화 + JPEG q90 압축 링잉이 검은 획 옆 흰 픽셀을 오버슈트 | 스트로크 방향 스무딩 후 피크 기반 경계 추출(`upscale_ink`); 원단 `0.845` 기준·`0.86` 클립 + **무손실 2K PNG 또는 JPEG q97** 강제 |
| **Blender 5.2 glTF 내보내기** | Draco 옵션을 켜도 무압축 GLB가 저장되고, Sheen `0.32`가 웹에서 `1.0`으로 번들거림 | `bpy 5.2.6` 휠에 `libbf_intern_draco_bridge.so` 누락(무음 실패) + glTF 익스포터가 Sheen Weight를 버리고 Tint만 기록 | `draco-glb`(`gltf-transform`+`draco3dgltf`) 별도 압축 후 JSON 검증; `weight × tint`를 tint에 선반영 + `/verify`에서 `sheen_weight_web` 검사 |
| **숨은 GPL / NC 라이선스 5종** | 메타데이터만 볼 때 통과했으나 실제 실행·환경 트리에서 금지 패키지 적발 | ① `TRELLIS.2`의 `cuBVH`(NVIDIA NC)·`RMBG-2.0`(CC BY-NC)·`plyfile`(GPL)·`easydict`(LGPL), ② `sentfromspacevr` RWT(GPL-3.0), ③ **PyPI `libigl` 휠 내부 `igl/copyleft/cgal`(GPL-3.0)** | 패키지 메타데이터가 아닌 **실제 `sys.modules` + 설치 폴더 트리 전수 스캔** 적용; `libigl` 완전 제거 후 순수 NumPy/SciPy `geom.py`(가중치 오차 ≤ `0.00016`)로 `rin-23`(MIT) 구동 |
| **XPBD 물리 & 동적 검증** | 뚫림 `0%`인데 겨드랑이가 76% 늘어나거나 단일 정점이 1200% 튀어 천을 관통 | 스키닝 90° 팔 들기 웹빙 + Warp `mesh_query_point_sign_normal`이 겨드랑이 바깥 20–60 mm 지점을 내부로 오탐 + CPU 잡에서 Warp 임포트 시 436 MiB CUDA 컨텍스트 생성 | 뚫림률과 **프레임별 신장률 p99** 병행 판정; 12 mm 초과 음수 부호 무시 + winding number 이중 검증; CPU 잡은 `CUDA_VISIBLE_DEVICES=""` 선지정; 동적 GLB AO 강도 `0.4` |
| **오프라인 `<model-viewer>` & 단독 셸** | 단독 의상 외부에 회색 얼룩이 비치고 오프라인 환경에서 Draco 로딩 실패 | 안쪽 면 행 간소화 시 긴 삼각형이 오목 주름을 1.4 mm 뚫고 나옴 + `<model-viewer>` 기본값이 `gstatic.com`에서 Draco WASM 요청 | 안쪽/바깥쪽 쿼드 대각선 일치 + `inside_poking_through` 검사; `vendor/draco/` 로컬 내장 및 `ModelViewerElement.dracoDecoderLocation` 선지정 후 외부 호스트 차단 테스트 |

---

## 하위 의존성 라이선스 감사 핵심 발견 ([`reports/license_audit.md`](reports/license_audit.md), [`reports/overfit_tee/license_audit.md`](reports/overfit_tee/license_audit.md))

1. **`TRELLIS.2` 이중 비상업 함정 발견 & 우회 실증:** `nvdiffrast`(NVIDIA NC)와 `briaai/RMBG-2.0`(CC BY-NC 4.0) 외에, MIT로 표기된 **`CuMesh` 내부 서브모듈 `third_party/cubvh/LICENSE_NVIDIA`**가 NVIDIA Instant-NGP 비상업 라이선스임을 적발. 본 벤치마크에서 **3종 모두 미로드·완전 대체**(자체 PyTorch UV 래스터라이저 IoU **`0.99995`**, Gate 1 `SAM 2` Apache-2.0)에 성공했습니다.
2. **`sentfromspacevr/robust-weight-transfer` GPL-3.0 오기 적발:** 흔히 MIT로 알려진 블렌더 애드온의 실제 `LICENSE`가 **`GPL-3.0`**임을 적발. 원저자 **`rin-23/RobustSkinWeightsTransferCode` (`MIT`)** + `libigl` (`MPL-2.0`) 교차 검증 결과 **p95 `0.07~0.36 mm` 이내 동일 스키닝** 확인.
3. **`SwiftTailor` 내 `CGAL` (GPL-3.0):** CPU 패널 삼각화 단계(`pygarment`)에서 `CGAL`을 필수 호출 → 상업 서비스 전 MIT/BSD 삼각화 교체 또는 상업 라이선스 필요.
4. **`SAM 3D Objects` 내 Inria NC & GPLv3:** `MoGe v1`은 MIT이나, 시작 시 Inria 비상업 파일 2건과 `igraph`/`pymeshfix`/`plyfile`(GPLv3)이 자동 임포트되어 상업 비권장.
5. **완전 배제 확인:** 유료 API(Meshy/Tripo), `RMBG-2.0`, `MoGe-2`, 한국 상업 제외 라이선스(Hunyuan3D 2.x) 전 구간 **0건 사용**.

---

## 원격 H200 서버 격리 및 상태 검증

- **Part 2 (`garment-bench`, [`reports/cleanup_verification.txt`](reports/cleanup_verification.txt)):** `sudo`/`apt` 0회, `/home/higgs/garment-bench` 단일 폴더 격리, 로컬 무결성 게이트(39종 `> 0 bytes`) 통과 후 원격 폴더·락·임시 SSH 키 완전 원복(`nvidia-smi 0 MiB`, `df 23G` 복구).
- **Part 3 (`garment-tee-bench`, [`reports/overfit_tee/cleanup_verification.txt`](reports/overfit_tee/cleanup_verification.txt)):** 동일 H200 서버 타 프로젝트 동시 실행 규칙에 따라 `/home/higgs/garment-tee-bench` 단일 격리 + `/tmp/gpu_tee.lock`으로 완주 후 **로컬 무결성 20/20 통과 및 본인 소속 GPU 프로세스 0건(VRAM 완전 반환)** 검증 완료. 운영 규칙 변경에 따라 원격 폴더·`.env`·`~/.ssh/authorized_keys`는 삭제하지 않고 보존.

---

## 저장소 구조 및 브랜치 안내

- **`main` 브랜치:**
  - `reports/`: Part 1([`final_comparison.md`](reports/final_comparison.md)), Part 2([`final_garment_comparison.md`](reports/final_garment_comparison.md), [`license_audit.md`](reports/license_audit.md)), Part 3([`overfit_tee/final_comparison.md`](reports/overfit_tee/final_comparison.md), [`overfit_tee/license_audit.md`](reports/overfit_tee/license_audit.md), [`overfit_tee/cleanup_verification.txt`](reports/overfit_tee/cleanup_verification.txt)) 및 통합 비교 시트
  - `deliverables/overfit_tee_web_share/`: 동료 웹사이트 공유용 단독 Draco `.glb`(Mode 2 기본본 + Mode 1 참고본), 오프라인 `<model-viewer>` `index.html`, `vendor/`(`model-viewer` + Draco WASM), 검수 시트
  - `specs/`: [`skin_spec.json`](specs/skin_spec.json), [`garment_contract.json`](specs/garment_contract.json), [`eval_rubric.md`](specs/eval_rubric.md), [`overfit_tee/contract.json`](specs/overfit_tee/contract.json), [`overfit_tee/eval_rubric.md`](specs/overfit_tee/eval_rubric.md)
  - `CLAUDE.md`: 아키텍처 규칙 및 Part 1~3 전 단계 누적 시행착오·재발 방지 규칙
  - `scripts/`: Part 1(아바타), Part 2(의상 3종), Part 3(`scripts/overfit_tee/` H200 부트스트랩·`/verify` Cycles+WebGL2 R3F·Gate 1·시트 생성)
  - `assets/`: 고정 테스트 사진 11장(셀카·전신 2장·의상 앞/뒤 6장·오버핏 레터링 티 앞/뒤 2장) 및 확정 GNM 마네킹(`gnm_mannequin.glb`)
- **태그 & 트랙별 구현 브랜치:**
  - `v1-avatar-realism-benchmark`: Part 1 아바타 벤치마크 완료 스냅샷
  - `garment-track-a` / `b` / `c` / `d` / `garment-phase25`: Part 2 의상 3종 트랙별 및 동적 물리 구현
  - `GukDaHye/overfit-tee-track-c`: Part 3 Track C (GNM 오버핏 패턴 + 정적 Warp XPBD + 단독 웹 패키징 스크립트)
  - `GukDaHye/overfit-tee-track-a`: Part 3 Track A (`TRELLIS.2-4B` `1024³` NC 3종 + `plyfile`/`easydict` 제거판)
  - `GukDaHye/overfit-tee-phase25`: Part 3 Phase 2.5 (`rin-23` MIT RWT + 순수 NumPy/SciPy `geom.py` + 라이브 `SpringBone` vs `NVIDIA Warp` GPU XPBD `int16` 캐시 + 실제 R3F WebGL2 계측)
