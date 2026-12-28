# avatar-realism-benchmark — 최종 비교 검증 및 채택 리포트 (Phase 3)

- **작성자:** Orchestrator & Verifier (Neon) — 독립 검증
- **완료 시각:** 2026-12-29
- **기준 환경:** 원격 GPU 서버 `higgs-ai@192.168.0.52` (NVIDIA GeForce RTX 5080 16GB VRAM, Linux) · Headless Blender 5.2.6 LTS (Cycles OPTIX, ACES 2.0 +0.75 EV, 중립 5600K 스튜디오 HDRI, FOV 40°, 512/256 spp no-denoise)
- **고정 입력 3장:** `assets/samples/test_selfie.png`, `assets/samples/test_body_fitted.png`, `assets/samples/test_body_loose.png`
- **통합 비교 시트:** [`reports/final_comparison_sheet.png`](final_comparison_sheet.png)

![Phase 3 Final Comparison Sheet](final_comparison_sheet.png)

---

## 0. 핵심 결론 (Executive Summary)

1. **Gate 1 (민머리 실사 GNM 얼굴 단독 검증): 합격 — 93 / 100점 (1회차 통과, 치명 결함 0건)**
   - `specs/skin_spec.json` 22개 피부 표현 기준 및 PBR 존 범위 **20 / 20 통과**.
   - **오른쪽 볼 점 100% 보존**(`L* 45.45`), De-lighting으로 원본 셀카의 좌우 조명 편차 **19.91 → 0.02 L\***로 제거, 4K 알베도 + 10종 요소 마스크 분리 + 공통 마이크로 노멀 타일(1024px) + Random Walk SSS + Fuzz/Sheen(`0.20 / 0.62`) + 각막 Clearcoat(`0.95 / 0.02`)로 도자기·플라스틱 광택 없이 자연스러운 피부결 구현.
   - 피크 VRAM `9.441 GB` (자체 프로세스 최대 `4.64 GB`, 종료 후 잔류 `0 MiB`).

2. **Gate 2 (동일 Gate 1 얼굴 기반 Track A vs Track B 비교): 양 트랙 모두 합격 — Track A `92 / 100` vs Track B `90 / 100`**
   - **Track A (`GNM Head + GNM Body`):** 단일 공유 토폴로지(`37,105` 정점 / `74,000` 삼각형)로 **목 틈새 `0.0 mm`**, 목 피부색 연속성 **`ΔE2000 0.871`**, Gate 1 얼굴 보존 **`ΔE76 0.12~0.47`**, 피크 VRAM `6.592 GB` (자체 `4.70 GB`), 순수 **Apache 2.0** 라이선스.
   - **Track B (`GNM Head + SAM 3D Body → MHR`):** 단일 사진 추론 **`2.8~3.0초`** (자체 VRAM `3.93 GB`, 전체 피크 `6.775 GB`), 헐렁한 블레이저·와이드팬츠 입력(`test_body_loose.png`)에서도 **어깨 `+0.7%`, 힙 `+1.4%`, 허리 `+4.5%`, 부피 `+4.5%`, Chamfer `1.88 mm`**로 의상 부피 왜곡에 매우 강한 복원력 입증. 이종 토폴로지 목 결합도 **`0.0 mm` 틈새 / `ΔE2000 0.402~0.553`** 달성. 단, `141,269` 정점(Track A 대비 **3.8배**), 하체 볼륨 과대 추정(`힙 105.4 cm / 64.5 L` vs Track A `97.4 cm / 57.2 L`), **SAM License(커스텀·게이트 승인제)** 및 `MoGe-2` 비상업(`CC BY-NC-SA 4.0`) 주의 필요.

3. **2단계 최종 채택 권고:**
   > **주 프로덕션 아바타 런타임으로 `Track A (GNM Head + GNM Body)`를 채택**하고, **전신 사진 자동 체형 입력(온보딩 UX)이 필요한 단계에서만 `Track B (SAM 3D Body → MHR)`를 서버측 체형 계측/초기화 추정기로 결합해 GNM Body 슬라이더로 매핑하는 하이브리드 아키텍처**를 권고합니다.

---

## 1. Track A vs Track B 항목별 종합 비교·점수표

### 1.1 정량·운영 벤치마크 비교표

| 비교 항목 | Gate 1 (기준 얼굴) | Track A (`GNM Head + GNM Body`) | Track B (`GNM Head + SAM 3D Body → MHR`) | 우위 |
|---|---|---|---|---|
| **독립 채점 총점 (100점 만점)** | **93 / 100 (PASS)** | **92 / 100 (PASS)** | **90 / 100 (PASS)** | **Track A (+2)** |
| **얼굴 실사감 / Gate 1 보존** | 기준 (93/100) | `20/20` (평균 `ΔE76 0.12~0.47`, 0 px 편차) | `20/20` (평균 `ΔE76 0.21~0.51`, 0 px 편차) | 동등 |
| **목 결합 틈새 (`neck_seam_gap_mm`)** | N/A | **`0.0 mm`** (원래 단일 공유 메쉬) | **`0.0 mm`** (커스텀 링 용접) | **Track A** (구조적 무결성) |
| **목 피부톤 연속성 (`Lab ΔE2000`)** | N/A | `0.871` 최악 섹터 / `0.385` 평균 (기준 ≤3.0) | **`0.402` (fitted) / `0.553` (loose)** (기준 ≤4.5) | **Track B** (근소 우위, 둘 다 <1.0 육안 불가) |
| **목 결합 시각 품질** | N/A | `24/25` (자연 쿼드 흐름, 측면 미세 각짐 1건) | `23/25` (측면 옅은 소프트 접합 주름 1건) | **Track A** |
| **체형 실루엣 정합 (`fitted` 기준)** | N/A | `164.6 cm · 57.2 L · 가슴 90.7 / 허리 69.9 / 힙 97.4 cm` (사진 슬림 체형에 더 근접) | `167.0 cm · 64.5 L · 가슴 79.2 / 허리 72.0 / 힙 105.4 cm` (하체·골반 다소 과대 추정) | **Track A** (슬림 실루엣 정합) |
| **의상 부피 왜곡률 (`fitted` vs `loose`)** | N/A | 해당 없음 (사용자 키·체중·체형 슬라이더 입력 — 옷 부피 영향 0%) | 키 `+0.4%`, 어깨 `+0.7%`, 가슴 `+3.6%`, **허리 `+4.5%`**, 힙 `+1.4%`, 허벅지 `+1.5%`, **부피 `+4.5%`**, **Chamfer `1.88 mm`**, p95 `4.63 mm`, Hausdorff `12.93 mm` | **Track A** (0% 왜곡) / **Track B** (사진 기반 치고 매우 양호) |
| **16GB 피크 VRAM (전체 / 자체)** | `9.441 GB` / `4.64 GB` | **`6.592 GB` / `4.70 GB`** (기준 <15 GB) | **`6.775 GB` / `3.93 GB`** 추론 · `4.45 GB` 렌더 (기준 <15 GB) | 동등 (둘 다 16GB 내 여유 충분) |
| **종료 후 잔류 VRAM** | `0 MiB` | `0 MiB` | `0 MiB` (단독 재검증 기준) | 동등 |
| **소요 시간 (추론/피팅 + 렌더)** | 피팅 72.5s + 세그 10.2s + 텍스처 66.2s + 렌더 107.8s | 사진 분석 11.9s + 슬라이더 피팅 5.2s (**17.1s**) + 바디 텍스처 ~40s + 15뷰 렌더 159.8s | **SAM3D 추론 `2.8~3.0s`** (+ 모델 로드 12.8~15.3s) + A-Pose/스티칭 + 15뷰 렌더 155~157s | **Track B** (추론 속도) |
| **메쉬 규모 (정점 / 삼각형)** | `17,821` / `35,324` | **`37,105` / `74,000`** (웹/모바일·의상 피팅 최적) | `141,269` / `282,140` (**3.8배 무거움**) | **Track A** |
| **PBR 스펙 범위 통과율** | `20 / 20` | `27 / 27` | `27 / 27` (fitted & loose 모두) | 동등 |
| **발가락·손톱 표현** | N/A | 일체형 발가락 (텍스처로 윤곽·발톱 보완) | 일체형 발가락 (발가락/손톱 없음) | **Track A** (근소 우위) |
| **상업 라이선스 & 배포 리스크** | **Apache 2.0** (Google GNM v4) | **Apache 2.0** (게이트 없음, 완전 오픈, 상업 제약 최소) | **SAM License** (커스텀·Meta 수동 게이트 승인·고지 의무) + **주의: `MoGe-2`는 2026-12-11부로 `CC BY-NC-SA 4.0` 비상업 전환** (미사용 필수) | **Track A** (압도적 우위) |

### 1.2 Gate 1 및 Gate 2 항목별 독립 채점 상세

#### Gate 1 — 민머리 실사 GNM 얼굴 (`eval_rubric.md` §1.2, 합격 기준 ≥ 80점 & 치명 결함 0건)
| 평가 항목 | 배점 | 득점 | 독립 검증 소견 |
|---|---:|---:|---|
| 정체성 유사도 및 3D 비율 | 25 | **22** | 정면·45°·90° 전 각도에서 `test_selfie.png` 동일 인물 즉시 인식(랜드마크 RMSE 3.58 px, 중앙값 1.56 px). 눈매가 셀카 대비 약간 둥글고 속눈썹 지오메트리 부재(-2), 입술이 셀카보다 살짝 밝은 핑크톤(-1). |
| 오른쪽 볼 점 보존 | 15 | **15** | `detail_crop` 및 `selfie_vs_render`에서 오른쪽 볼(화면 좌측) 점 위치·크기·불규칙 색소·미세 볼록감 100% 유지(`L* 45.45`), 반대 볼 미러링 오염 없음. |
| De-lighting 및 옆·뒷면 보완 | 15 | **14** | 좌우 볼 명도차 `19.91 → 0.02 L*` 달성, `lighting_rotation(HDRI 90°)`에서 구워진 그림자·하이라이트 없음. 귀 디테일이 볼 대비 다소 부드러움(-1). |
| 도자기·플라스틱 광택 제거 | 20 | **19** | `18 px/mm` 확대에서 미세 피부결·모공 요철, 자연스러운 T존·볼 거칠기 분화(`0.445` vs `0.520`), Random Walk SSS, 솜털 Fuzz/Sheen(`0.20`)으로 인형/수채화 느낌 완전 배제(-1 미세 콧등 질감 변화 여지). |
| `skin_spec.json` 준수 | 15 | **14** | 톤 균일도·홍조·다크서클·큰 모공·주름 **13.5%** 정돈(스펙 10~15% 정중앙), 일시 잡티 1.33% 정리, 피부톤·혈색 유지(-1 입술 채도). |
| 민머리 두피 및 안구 실사감 | 10 | **9** | 잔머리·헤어라인 얼룩 0건, 각막 이중 캐치라이트·홍채 섬유·깨끗한 공막 구현(-1 속눈썹 3D 카드 미구현). |
| **합계** | **100** | **93** | **GATE 1 PASS (치명 결함 0건)** |

#### Gate 2 — Track A vs Track B (`eval_rubric.md` §2.2, 합격 기준 ≥ 78점 & 치명 결함 0건)
| 평가 항목 | 배점 | Track A | Track B | 비교 소견 |
|---|---:|---:|---:|---|
| Gate 1 얼굴 보존 | 20 | **20** | **20** | 두 트랙 모두 Gate 1 얼굴 정점·4K PBR·볼 점·안구를 0 px 편차로 완벽 보존(`ΔE76 0.12~0.51`). |
| 목 결합 지오메트리 & 연속성 | 25 | **24** | **23** | 둘 다 틈새 `0.0 mm`, `ΔE2000 < 0.9` 달성. Track A는 동일 GNM 쿼드 흐름으로 구조적 내구성 우위; Track B는 측면 목에 미세한 소프트 접합 주름 1건. |
| 체형 비율 & 실루엣 정합 | 25 | **20** | **19** | Track A는 슬림 체형 실루엣(`57.2 L / 힙 97.4 cm`)이 사진과 더 부합하고 슬라이더로 즉시 조정 가능. Track B는 자동 3초 추론·헐렁한 옷 내성(Chamfer 1.88 mm)이 우수하나 하체 볼륨(`64.5 L / 힙 105.4 cm`) 과대 추정 및 삼각근 각짐 존재. 두 트랙 모두 두신비(1:7.5~7.6 vs 사진 1:6.0) 및 일체형 발가락 한계 공유. |
| 피부·재질 연속성 (얼굴→목→몸) | 15 | **14** | **14** | 두 트랙 모두 바디 4K PBR(SSS·Sheen·마이크로 그레인) 매칭으로 목 경계 단절 없음. |
| 구도·벤치마크 비교 가능성 | 15 | **14** | **14** | 동일 ACES 2.0 +0.75 EV, 동일 38.0° A-Pose, 동일 3구도×4각도 정합. (`upper_body` 카메라 고도 미세 상향 공통 -1). |
| **합계** | **100** | **92** | **90** | **GATE 2 BOTH PASS (치명 결함 0건)** |

---

## 2. 본 프로젝트 2단계 최종 채택 권고안

### 권고안: **Track A (`GNM Head + GNM Body`) 주 채택 + Track B (`SAM 3D Body`) 선택적 체형 추정기 하이브리드**

#### 1) 주 프로덕션 런타임 아바타로 **Track A (`GNM Head + GNM Body`)**를 채택해야 하는 5가지 이유
1. **상업 라이선스 무결성 (Apache 2.0):** `google/gnm-v4`, `glr-v4`, `gmr-v4` 전체 스택이 순수 Apache 2.0이며 Meta 수동 게이트 승인이나 커스텀 SAM License 고지, `MoGe-2` 비상업(`CC BY-NC-SA 4.0`) 오염 리스크가 전혀 없습니다.
2. **가벼운 단일 토폴로지 & 의상 피팅 호환성:** Track A는 **37,105 정점(74,000 삼각형)** 단일 공유 메쉬로, Track B(`141,269` 정점, 3.8배) 대비 모바일 Three.js 렌더링·리깅·실시간 의상 시뮬레이션(기존 `3d_poc` GNM 의상 피팅 파이프라인 포함)에 압도적으로 유리합니다.
3. **구조적 목 무결성:** 목 절단/이종 토폴로지 재용접 코드가 필요 없으며, 어떤 체형 슬라이더·표정·목 회전에서도 목 이음새 틈새 `0.0 mm`와 연속 노멀이 수학적으로 보장됩니다.
4. **옷 부피 왜곡 0% & 사용자 미세 조정 가능:** 헐렁한 옷 사진으로 인한 허리 `+4.5%` / 가슴 `+3.6%` 왜곡 없이 키·몸무게·체형 슬라이더로 즉각 미세 조정이 가능합니다.
5. **실측 슬림 체형 정합 우위:** 동일 기준 사진(`test_body_fitted.png`)에서 Track B가 하체를 다소 넓게(`힙 105.4 cm / 64.5 L`) 추정한 반면, Track A(`힙 97.4 cm / 57.2 L`)가 실제 슬림 비율에 더 정확히 부합했습니다.

#### 2) Track B (`SAM 3D Body → MHR`)의 전략적 활용 방안 (Phase 2 확장 옵션)
- 이번 벤치마크에서 확인한 Track B의 최대 강점은 **3초 이내 단일 전신 사진 추론(자체 VRAM 3.93 GB)**과 **오버사이즈 블레이저에서도 Chamfer 1.88 mm · 어깨 +0.7% · 힙 +1.4% 수준의 의상 관통 복원력**입니다.
- 따라서 **MHR 메쉬를 그대로 런타임 아바타로 쓰지 말고**, 사용자가 "전신 사진 1장으로 내 체형 자동 맞추기"를 원할 때 **서버 백엔드에서 `SAM 3D Body`로 3D 체형 치수(어깨·가슴·허리·힙·사지 길이)만 3초 만에 추출 → Track A `GNM Body` 슬라이더 파라미터로 자동 피팅한 뒤 사용자 미세 조정 UI로 넘기는 하이브리드 구조**를 추천합니다.
- 이 구조를 쓰면 **① 1사진 자동 온보딩 UX(Track B 장점)**와 **② 37K 단일 GNM 메쉬·의상 피팅 호환·0mm 목 무결성·Apache 2.0 런타임(Track A 장점)**을 동시에 확보할 수 있습니다.
  - *(주의: 상업 서비스에서 서버측 SAM 3D Body를 사용할 경우 `SAM License` 고지 의무 준수 및 `MoGe-2` 가중치 절대 배제 필수)*

#### 3) 2단계 구현 시 즉시 보완할 미세 개선 백로그 (Gate 1·2 관찰 기반)
1. **속눈썹 3D 카드/커브 추가 & 입술 채도 보정:** Gate 1의 가장 눈에 띄는 잔여 갭(눈매 둥글어 보임, 입술 약간 밝음) 해소.
2. **두신비(Head-to-Body Ratio) 사용자/사진 연동 옵션:** 현재 1:7.5 고정 비율로 인해 실제 사진(~1:6.0~6.5) 대비 머리가 작아 보이는 현상을 키 입력값 기반으로 자동 보정.
3. **발가락 분리 메쉬(또는 신발 기본 착용) 및 쇄골/견갑 노멀 보강:** GNM Body 일체형 발가락과 부드러운 쇄골·어깨 음영 디테일 보강.
4. **카메라 고도 보정:** `/verify` `upper_body` 카메라를 눈높이에 맞춰 고개가 살짝 들려 보이는 원근 제거.

---

## 3. `CLAUDE.md` 누적 시행착오 및 재발 방지 규칙 요약 (총 44건)

프로젝트 진행 중 발생한 빌드 실패·VRAM 경합·렌더링 왜곡·접합 결함을 해결할 때마다 `CLAUDE.md` Section 7에 즉시 기록한 핵심 규칙 요약입니다.

| 단계 | 핵심 시행착오 (Root Cause) | 재발 방지 규칙 (Prevention Guard) |
|---|---|---|
| **Phase 0** (환경·하네스) | 타 사용자(`jenkins`, ~11.7 GB) 작업이 GPU를 공유해 전체 VRAM 지표가 오염됨 | 모든 GPU 실행은 `scripts/gpu_lock.sh`(`/tmp/gpu_bench.lock`) + `vram_monitor.py --wait-below-mib` 경유, `own_process_peak_mib`와 `residual_excluding_foreign_mib` 병행 기록 |
| **Phase 0** (색관리) | Blender 5.2 headless에서 `ACES` 이름 미인식 및 `ACES 2.0` 기본 노출이 어두움(회색 0.18 → sRGB 89) | `ACES 2.0` 직접 할당 후 전 에셋 동일하게 **`+0.75 EV`(sRGB 117)** 고정 |
| **Phase 0** (포맷·UV) | GLB는 피부 SSS를 소실하고 Sheen을 분필처럼 재임포트; GNM 눈·치아·혀는 0~1 UV가 피부와 중첩; `Image.scale()` 단독으로는 2K 미적용 | 피부 검수는 반드시 **`.blend` 제출**(GLB는 지오메트리 전용), 눈/치아 별도 머티리얼 분리, 2K 모드는 복사본 리사이즈 후 `pack()`, 정점 수는 용접 기준(`vertex_count`) 비교 |
| **Phase 1** (GNM 피팅) | `posed_verts`가 OpenCV 카메라 좌표계(`+z` 전방)라 z 부호로 앞면 판정 불가; CPU JAX 피팅(~75s) | 시선 벡터 내적으로 가시성 계산, `own_process_peak_mib`로 자체 VRAM 확인 |
| **Phase 1** (De-lighting·마스크) | 8-bit 사진 De-lighting 시 색노이즈·주름 오렌지 번짐; 밝기 임계값 콧구멍 마스크가 콧방울까지 오염; 2D 눈썹 마스크가 투영 시 뒤통수에 찍힘 | 저주파 색노이즈 블러 및 주름 채도 감쇠, 기하 비가시성 기반 콧구멍 마스크, **모든 2D 마스크에 1차 표면 깊이 테스트 AND 적용 + 뒷통수 렌더 확인** |
| **Phase 1** (안구·눈꺼풀·입술) | 피팅 눈꺼풀이 사진보다 ~1mm 작아 흰자가 눈꺼풀에 투영; 홍채 기본 Specular로 회색 동공; 각막 굴절 껍질이 그림자 레이 차단해 회색 공막; 미세 입술 틈(0.2mm) | 눈 주위 외곽 피부 리필+속눈썹 뿌리 페인팅, 홍채 `Specular IOR Level = 0`, 각막 그림자/디퓨즈 레이 `Transparent BSDF` 혼합, 입술 닫힘 보정(≤0.76mm) 리포트 |
| **Phase 1** (노멀·검수) | 마이크로 노멀을 매크로에 직렬 체이닝하면 2K 모드에서 둘 다 꺼짐; 텍스처 연결 입력이 범위 검사에서 `null` | `N = normalize(N_macro + w*(N_micro - N_geom))` 병렬 합성, 정점 샘플링(p1~p99) 기반 `spec_range_check` 및 `iris`/`sclera` 분리 |
| **Phase 2A** (GNM Body 결합) | `gnm_head`와 `gnm_body`의 `face_*` 기저 및 목 관절 높이(~6cm)가 불일치; 정면 사진만으로 흉곽 두께 과대(97cm); 바디 UV 단위(1.7m) 차이 | 17,821 정점 1:1 서브메쉬 매핑(`body UV = head UV/2 + (0, 0.5)`) + 중목~+45mm 이중조화(biharmonic) 블렌드, 흉곽 깊이 약한 사전제약 명시, 바디 마이크로 타일 155× 반복(물리 11mm 일치) |
| **Phase 2B** (HF·환경·라이선스) | 게이트 레포 API는 200이어도 파일은 403; 서버에 `g++` 없어 detectron2 빌드 실패; `mhr` 패키지 설치 시 체크포인트 `mhr_model.pt` 무시; **`MoGe-2`가 2026-12-11 `CC BY-NC-SA 4.0` 비상업 전환** | 3개 핵심 파일 바이트 Range(200/206) 직접 검증, `.toolchain/` 로컬 conda-forge `gxx` 설치, `.venv-sam3d`에 `mhr` 금지, 기본 카메라(47.1° FOV) 사용 및 `--fov moge2` 옵트인 격리 |
| **Phase 2B** (MHR A-Pose·목 용접·질감) | MHR 제로 포즈가 다리를 양쪽 6.8° 벌림; scipy 상대 차분 스텝 붕괴; 130~203번 파라미터 초기화 시 뼈 길이 파괴; 3mm 스냅 시 목 링 접힘; 평균색 ΔE는 맞는데 **피부 미세 그레인이 목에서 끊김**(48spp 프리뷰에서 노이즈에 은폐) | 다리·발목 롤(122/126) 포함 중앙차분(0.01 rad) 스켈레톤 솔버, 0~129 포즈만 초기화, 스냅 ≤1.5mm + 별모양 링 검증 + 48후보 최근접점, **Gate 1 셰이더 그래프 복제 + 밴드 대비 매칭 + 풀 샘플 목 검수** |

---

## 4. 전체 산출물 경로 인덱스

- **프로젝트 규격 & 누적 규칙:** [CLAUDE.md](../CLAUDE.md), [specs/skin_spec.json](../specs/skin_spec.json), [specs/eval_rubric.md](../specs/eval_rubric.md)
- **Phase 0 검증 하네스:** [.claude/skills/verify/SKILL.md](../.claude/skills/verify/SKILL.md), [scripts/verify.py](../scripts/verify.py), [scripts/gpu_lock.sh](../scripts/gpu_lock.sh)
- **Phase 1 (Gate 1) 고정 얼굴 에셋:**
  - `outputs/gate1/gnm_head_gate1.blend`, `outputs/gate1/gnm_head_params.npz`, `outputs/gate1/textures/` (4K + 10 masks), `outputs/gate1/textures_2k/`
  - `outputs/gate1/verify/contact_sheet.png`, `outputs/gate1/verify/selfie_vs_render.png`, `outputs/gate1/verify/metrics.json`, `outputs/gate1/REPORT.md`
- **Phase 2 Track A (`track-a` worktree & 병합 코드):**
  - `scripts/track_a/run_track_a.py`, `scripts/remote/track_a/`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-a/outputs/track_a/verify/contact_sheet.png`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-a/outputs/track_a/verify/fitted_vs_track_a.png`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-a/outputs/track_a/verify/metrics.json`
- **Phase 2 Track B (`track-b` worktree & 병합 코드):**
  - `scripts/track_b/run_track_b.py`, `scripts/remote/track_b/`, `tests/test_track_b_units.py`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-b/outputs/track_b/body_distortion_metrics.json`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-b/outputs/track_b/fitted_vs_loose_distortion.png`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-b/outputs/track_b/verify_fitted/contact_sheet.png`
  - `/Users/dahye/orca/workspaces/avatar-realism-benchmark/track-b/outputs/track_b/verify_loose/contact_sheet.png`
- **Phase 3 최종 리포트 & 통합 시트:**
  - [reports/final_comparison.md](final_comparison.md)
  - [reports/final_comparison_sheet.png](final_comparison_sheet.png)
