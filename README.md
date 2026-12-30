# Avatar Realism & 3D Garment Conversion Benchmark

실사 3D 가상 피팅룸 구축을 위한 **2단계 자율 검증 벤치마크(End-to-End Verification Benchmark)** 저장소입니다.
모든 트랙은 **역할 분리(Orchestrator & Verifier 독립 채점 vs Builder 구현)**, **동일 ACES 2.0 (+0.75 EV) · 중립 5600K 스튜디오 HDRI · FOV 40° `/verify` 하네스**, **하위 의존성 라이선스 전수 감사** 원칙하에 검증되었습니다.

- **Part 1 — Avatar Realism Benchmark (`v1-avatar-realism-benchmark`):** 민머리 실사 GNM 얼굴 파이프라인 검증(Gate 1) 후 동일 얼굴 기반 **`Track A (GNM Body)` vs `Track B (SAM 3D Body → MHR)`** 비교 (RTX 5080 16GB)
- **Part 2 — Garment Conversion Benchmark (`main` + `garment-track-*` / `garment-phase25`):** 확정 GNM 마네킹(`37,105` 정점, Apache 2.0) 위에 2D 의상 사진을 3D 착용 의상으로 변환하는 **`Track A (TRELLIS.2 1024³/1536³)` vs `Track B (SwiftTailor)` vs `Track C (GNM 템플릿)` vs `Track D (SAM 3D Objects)`** × **Mode 1(앞면 단독) vs Mode 2(앞+뒤)** × **Phase 2.5 오버핏 동적 모션(`RWT + SpringBone` vs `NVIDIA Warp GPU XPBD`)** 풀스펙 비교 (H200 NVL 141GB)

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

## 하위 의존성 라이선스 감사 핵심 발견 ([`reports/license_audit.md`](reports/license_audit.md))

1. **`TRELLIS.2` 이중 비상업 함정 발견 & 우회 실증:** `nvdiffrast`(NVIDIA NC)와 `briaai/RMBG-2.0`(CC BY-NC 4.0) 외에, MIT로 표기된 **`CuMesh` 내부 서브모듈 `third_party/cubvh/LICENSE_NVIDIA`**가 NVIDIA Instant-NGP 비상업 라이선스임을 적발. 본 벤치마크에서 **3종 모두 미로드·완전 대체**(자체 PyTorch UV 래스터라이저 IoU **`0.99995`**, Gate 1 `SAM 2` Apache-2.0)에 성공했습니다.
2. **`sentfromspacevr/robust-weight-transfer` GPL-3.0 오기 적발:** 흔히 MIT로 알려진 블렌더 애드온의 실제 `LICENSE`가 **`GPL-3.0`**임을 적발. 원저자 **`rin-23/RobustSkinWeightsTransferCode` (`MIT`)** + `libigl` (`MPL-2.0`) 교차 검증 결과 **p95 `0.07~0.36 mm` 이내 동일 스키닝** 확인.
3. **`SwiftTailor` 내 `CGAL` (GPL-3.0):** CPU 패널 삼각화 단계(`pygarment`)에서 `CGAL`을 필수 호출 → 상업 서비스 전 MIT/BSD 삼각화 교체 또는 상업 라이선스 필요.
4. **`SAM 3D Objects` 내 Inria NC & GPLv3:** `MoGe v1`은 MIT이나, 시작 시 Inria 비상업 파일 2건과 `igraph`/`pymeshfix`/`plyfile`(GPLv3)이 자동 임포트되어 상업 비권장.
5. **완전 배제 확인:** 유료 API(Meshy/Tripo), `RMBG-2.0`, `MoGe-2`, 한국 상업 제외 라이선스(Hunyuan3D 2.x) 전 구간 **0건 사용**.

---

## 원격 H200 서버 격리 및 원복 검증 ([`reports/cleanup_verification.txt`](reports/cleanup_verification.txt))

- **격리 준수:** 전 구간 `sudo`/`apt` 0회, `/home/higgs/garment-bench` 단일 폴더 격리(`isolation_clean: true`), 전역 dotfiles(`.bashrc`/`.profile`/`.bash_logout`) SHA-256 100% 불변, `~/.cache/huggingface` 등 외부 캐시 0건.
- **자동 원복 완료:** 로컬 무결성 게이트(리포트·통합 시트·최종 `.glb` 39종 `> 0 bytes`) 통과 후 `/home/higgs/garment-bench` 및 `/tmp/gpu_garment.lock` 삭제, `nvidia-smi` **`0 MiB` / 프로세스 0**, `df -h /` 초기 **`23G (2%)`** 복구 확인 및 원격 `~/.ssh/authorized_keys` 임시 키 1줄 제거 마감.

---

## 저장소 구조 및 브랜치 안내

- **`main` 브랜치:**
  - `reports/`: 최종 리포트([`final_comparison.md`](reports/final_comparison.md), [`final_garment_comparison.md`](reports/final_garment_comparison.md), [`license_audit.md`](reports/license_audit.md), [`cleanup_verification.txt`](reports/cleanup_verification.txt)) 및 통합 비교 시트
  - `specs/`: [`skin_spec.json`](specs/skin_spec.json), [`garment_contract.json`](specs/garment_contract.json), [`eval_rubric.md`](specs/eval_rubric.md)
  - `CLAUDE.md`: 아키텍처 규칙 및 전 단계 누적 시행착오·재발 방지 규칙
  - `scripts/`: Phase 0·1·2(아바타 Track A/B) 및 의상 Phase 0·1(`/verify`, `SAM 2`, `fit_garment.py`) 코드
  - `assets/`: 고정 테스트 사진 9장(셀카·전신 2장·의상 앞/뒤 6장) 및 확정 GNM 마네킹(`gnm_mannequin.glb`)
- **태그 & 트랙별 구현 브랜치:**
  - `v1-avatar-realism-benchmark`: Part 1 아바타 벤치마크 완료 스냅샷
  - `garment-track-a`: Track A (`TRELLIS.2-4B` `1024³`/`1536³` + `nvdiffrast`/`cuBVH`-free UV 베이크)
  - `garment-track-b`: Track B (`SwiftTailor` PatternMaker + GarmentSewer)
  - `garment-track-c`: Track C (`GNM 표준 템플릿` + PBR 투영)
  - `garment-track-d`: Track D (`SAM 3D Objects` 대조군)
  - `garment-phase25`: Phase 2.5 (`RWT + SpringBone` vs `NVIDIA Warp GPU XPBD` 24프레임 동적 비교)
