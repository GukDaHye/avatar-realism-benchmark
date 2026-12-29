# Sub-Dependency Commercial License Audit (`reports/license_audit.md`)

- **작성자:** Orchestrator & Verifier (Neon) — 독립 라이선스 감사 (엔지니어링 감사이며 법률 자문은 아님)
- **감사 일자:** 2026-12-29
- **감사 범위:** `garment-conversion-benchmark`의 Phase 1(공통 전처리), Phase 2(Track A / B / C / D), Phase 2.5(동적 리깅·물리)에서 **실제 추론·변환·내보내기 경로에 로드되는 모든 모델 가중치, 벤더드 코드, Python/CUDA 패키지**
- **절대 금지 준수 확인:**
  - 외부 유료 API (Meshy, Tripo 등): **미사용 (0건)**
  - 한국 상업 서비스 제외 라이선스 (Hunyuan3D 2.0/2.1 등): **미사용 (0건)**
  - 비상업(NC) 가중치 (`briaai/RMBG-2.0` CC BY-NC 4.0, `MoGe-2` CC BY-NC-SA 4.0): **전 트랙 완전 배제 (미다운로드·미실행)**

---

## 1. 트랙별 종합 상업 라이선스 위험 등급 요약

| 모듈 / 트랙 | 핵심 모델 & 코드 | 치명·고위험 하위 의존성 발견 | 상업 위험 등급 | 실서비스 회피 / 해결 방안 |
|---|---|---|---|---|
| **고정 마네킹 (`GNM v4`)** | `google/gnm-v4` (`Apache-2.0`) | 없음 | **낮음 (안전)** | 고지문 유지 |
| **Phase 1 전처리 (`SAM 2`)** | `facebook/sam2.1-hiera-large` (`Apache-2.0`) | 없음 | **낮음 (안전)** | 고지문 유지 |
| **Track C (`GNM 템플릿`)** | 자체 템플릿 + GNM (`Apache-2.0`) + OpenCV/SciPy | `bpy` (`GPL-3.0`, 오프라인 서버 도구 전용) | **낮음 (안전)** | 서버 백엔드 도구로만 실행 시 출력 `.glb`는 GPL 비적용. 배포 소프트웨어에 `bpy` 미포함 |
| **Track A (`TRELLIS.2-4B`)** | `TRELLIS.2-4B` (`MIT`) + `DINOv3` (Meta 커스텀) + `O-Voxel`/`FlexGEMM` (`MIT`) | **① `nvdiffrast`/`nvdiffrec` (NVIDIA NC)**, **② `CuMesh/third_party/cubvh` (NVIDIA Instant-NGP NC 숨겨진 2차 라이선스!)**, ③ `briaai/RMBG-2.0` (CC BY-NC 4.0) | **중간 (우회 완료 시 조건부 안전)** | **본 벤치마크에서 `RMBG-2.0`·`nvdiffrast`·`cuBVH` 3종 모두 로드 없이 완전 대체 실증(IoU 0.99995)!** 상업 빌드 시 `CuMesh` `setup.py`에서 `cubvh` 확장 제거 + `DINOv3 License` 고지/법무 확인 |
| **Track B (`SwiftTailor`)** | `Qualcomm-AI-research/garment-gen` (`BSD-3-Clause-Clear`) + `GarmentCode` (`MIT`) + `InternVL3-2B`/`Qwen2.5` (`MIT`/`Apache-2.0`) | **① `CGAL` (`GPL-3.0-or-later`)** — `pygarment`가 패턴 삼각화에 필수 호출! ② `BSD-3-Clause-Clear` 특허권 비부여 ③ `GarmentCode/assets/bodies` GPL/SMPL 혼재 | **높음 (CGAL 교체 필수)** | 상업 서비스 전 `pygarment`의 `CGAL` 삼각화를 MIT/BSD(`triangle`/SciPy/EarCut)로 교체하거나 CGAL 상업 라이선스 구매, `assets/bodies` 삭제, Qualcomm 특허 검토 필요 |
| **Track D (`SAM 3D Objects`)** | `facebook/sam-3d-objects` (커스텀 `SAM License`) + `MoGe v1` (`MIT`) + `DINOv2` (`Apache-2.0`) | **① 벤더드 Inria/GRAPHDECO 비상업 파일 2개**(`gaussian_render.py`, `general_utils.py`)가 시작 시 임포트됨 ② **GPLv3 패키지 3종**(`igraph`, `pymeshfix`, `plyfile`) + `easydict`(LGPLv3) ③ 커스텀 `SAM License` | **높음 (상업 비권장)** | Gaussian 디코더 제거 + Inria 파일 2개 삭제/재작성 + GPLv3 패키지 교체 + Meta `SAM License` 법무 승인 필요 |
| **Phase 2.5 Method 1 (`RWT`)** | `sentfromspacevr/robust-weight-transfer` | **치명 발견: MIT가 아니라 `GPL-3.0`!** (파일 헤더 `GPL-2.0-or-later`, 레포 `LICENSE`는 GPL-3.0) | **높음 → 교체 시 낮음** | 원저자 공식 구현 **`rin-23/RobustSkinWeightsTransferCode` (`MIT`)** + `libigl` (`MPL-2.0`)로 교체! 본 벤치마크 교차 검증 결과 **p95 0.07~0.36 mm 이내 동일 스키닝** 확인 |
| **Phase 2.5 Method 2 (`Warp XPBD`)** | `warp-lang 1.20.1` (`Apache-2.0`) + 자체 XPBD 커널 | 없음 (CUDA 런타임 휠 재배포 조항 준수) | **낮음 (안전)** | `warp-lang` Apache-2.0 + 자체 커널로 상업 즉시 적용 가능 |

---

## 2. 본 벤치마크에서 실증된 4대 숨겨진 라이선스 함정 및 회피 결과

### 함정 1 — `TRELLIS.2`의 `nvdiffrast` 및 `CuMesh/cuBVH` 이중 비상업(NC) 함정
- **발견:**
  1. `microsoft/TRELLIS.2`와 `o-voxel`은 `MIT`이지만, `o_voxel/__init__.py`가 `o_voxel/postprocess.py`를 무조건 임포트하며 `nvdiffrast`(**NVIDIA Source Code License 1-Way Commercial — 제3자 연구·평가 전용**)를 요구합니다.
  2. **더 은밀한 2차 함정:** `CuMesh`는 루트와 서브모듈에 `MIT` `LICENSE`가 있지만, **`third_party/cubvh/LICENSE_NVIDIA`**에 **NVIDIA Instant-NGP 비상업(연구·평가 전용)** 라이선스가 별도로 들어 있고, 공식 `o_voxel.postprocess.to_glb`와 `cumesh/__init__.py`가 이를 무조건 로드합니다.
  3. `pipeline.json` 기본값인 `briaai/RMBG-2.0`은 **CC BY-NC 4.0**이며 `preprocess_image=False`를 줘도 `from_pretrained`에서 자동 로드를 시도합니다.
- **실험 검증 결과 (`nvdiffrast_audit.json`):**
  - `rembg.BiRefNet` 생성자를 로드 전에 차단해 `RMBG-2.0` 미다운로드·미실행 확인(Gate 1 `SAM 2` Apache-2.0 대체).
  - `TRELLIS.2` 추론 자체는 `nvdiffrast`·`nvdiffrec`·`cuBVH`를 **전혀 호출하지 않음**을 실증.
  - 자체 PyTorch UV 래스터라이저 + SciPy KD-Tree (`uv_bake.py`)로 `to_glb`를 대체해 공식 `nvdiffrast` 대비 **커버리지 IoU `0.99995`, 위치 오차 p99 `6e-5` 복셀**로 9건 전량 무결성 추출 성공!
  - **상업 배포 조건:** `CuMesh` 빌드 시 `setup.py`에서 `_cubvh` 확장을 삭제하고 `nvdiffrast`/`nvdiffrec` 미설치 빌드 유지 + `DINOv3 License`(전 세계 로열티 프리, 상업 금지·한국 제외 조항 없음, 단 ITAR/군사 금지 및 가중치 재배포 시 라이선스 첨부 의무) 준수.

### 함정 2 — `SwiftTailor` (`GarmentCode/pygarment`) 내부의 `CGAL` (`GPL-3.0-or-later`)
- **발견:** `Qualcomm-AI-research/garment-gen`은 `BSD-3-Clause-Clear`(특허권 비부여), `GarmentCode`는 `MIT`이지만, PatternMaker와 GarmentSewer 사이에서 모든 재봉 패턴 패널을 삼각화하는 `pygarment/meshgen`이 **`cgal` (`GPL-3.0-or-later`)**을 런타임 필수 호출합니다.
- **추가 확인:** `OpenGVLab/InternVL3-2B-Instruct`(`MIT`+`Apache-2.0`), `Qwen2.5-1.5B`(`Apache-2.0`), `GarmentCodeData v2`(`CC BY 4.0`, 단 CAESAR 기반 바디 모델 라이선스 미명시), `GCD-MM` 캡션(데이터셋 페이지 라이선스 미명시), `GarmentCode/assets/bodies`(GPL-3.0 파생 바디 파일 포함).
- **회피 방안:** 상업 백엔드 탑재 전 `CGAL` 2D 제약 델로네 삼각화를 BSD/MIT 라이브러리로 교체하거나 CGAL 상업 라이선스 취득 + `assets/bodies` 제거 + Qualcomm 특허 검토.

### 함정 3 — `sentfromspacevr/robust-weight-transfer`의 `GPL-3.0` 오기(誤記) 발견
- **발견:** 초기 지시 및 커뮤니티에서 MIT로 알려진 `sentfromspacevr/robust-weight-transfer` 블렌더 애드온은 실제 레포 `LICENSE`가 **`GPL-3.0`**(소스 헤더 `GPL-2.0-or-later`)입니다.
- **실증 해결:** 원논문 저자의 공식 저장소 **`rin-23/RobustSkinWeightsTransferCode`**는 진짜 **`MIT`**(`libigl` `MPL-2.0` + `robust-laplacian`/`geometry-central` `MIT`)이며, Phase 2.5 6벌 교차 검증 결과 두 구현의 스키닝 결과 차이가 **Track C p95 `0.07~0.17 mm`**, **Track B p95 `0.12~0.36 mm`**로 사실상 동일함을 확인했습니다. **상업 서비스에서는 반드시 `rin-23` MIT 구현체를 사용해야 합니다.**

### 함정 4 — `SAM 3D Objects`의 Inria 비상업 코드 임포트 및 GPLv3 의존성
- **발견:** `facebook/sam-3d-objects`는 `MoGe v1` (`Ruicheng/moge-vitl`, **MIT**)을 사용해 `MoGe-2` (CC BY-NC-SA 4.0)는 피했으나, 패키지 임포트 시점에 **Inria/GRAPHDECO 비상업 파일 2개**(`gaussian_render.py`, `general_utils.py`)와 **GPLv3 패키지 3종**(`igraph`, `pymeshfix`, `plyfile`) + `easydict`(`LGPLv3`)를 자동 로드합니다.
- **실증:** 본 벤치마크에서는 메시 디코더만 로드하고 Inria 파일의 모든 함수를 예외 스텁으로 막아 `0회 호출`을 검증했으나, 상업 서비스에서는 해당 파일 삭제/재작성 및 GPL 패키지 제거 + 커스텀 `SAM License` 법무 검토가 필수입니다.

---

## 3. 오프라인 서버 도구(`Blender / bpy`, GPL-3.0) 사용 원칙
- Blender(`bpy 5.2.6`)는 `GPL-3.0-or-later`이나, Blender 공식 FAQ 및 GPL 원칙상 **Blender를 도구로 실행해 생성된 결과 데이터(`.glb`, `.blend`, 텍스처, 렌더링 이미지)에는 GPL이 전염되지 않습니다.**
- 단, **`bpy`를 import하는 Python 스크립트를 외부에 배포(클라이언트 앱 번들 등)하면 GPL 적용 대상**이 되므로, 반드시 **사내 백엔드 서버 내부 오프라인 변환 워커로만 격리 실행**하거나(웹 클라이언트에는 생성된 `.glb`만 전송), 배포가 필요할 경우 `trimesh`/`pygltflib`/`scipy` 순수 MIT/BSD 스택으로 대체해야 합니다.

---

## 4. 상세 JSON 근거 파일
- Track A: `garment-track-a/outputs/track_a/license_audit_track_a.json`, `nvdiffrast_audit.json`
- Track B: `garment-track-b/outputs/track_b/license_audit_track_b.json`
- Track C: `garment-track-c/outputs/track_c/license_audit_track_c.json`
- Track D: `garment-track-d/outputs/track_d/license_audit_track_d.json`
- Phase 2.5: `garment-phase25/outputs/phase25/license_audit_phase25.json`
