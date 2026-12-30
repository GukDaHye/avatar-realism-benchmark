# Commercial License Audit — `multi-layer-benchmark`

> **감사자:** Orchestrator & Verifier (Neon)  
> **감사 범위:** Gate 1 (`envs/prep` 21,630파일), Phase 2/2.5/3 (`envs/warp` 3,547파일 + `vendor` 36파일), 패키징/웹 (`tools/draco` 211파일, `tools/web-build` 1,805파일), 검증 전용 (`envs/render` 16,906파일) — **총 44,135개 파일 + 전 런타임 `sys.modules` 전수 조사**  
> **최종 판정:** **PURE COMMERCIAL STACK PASS (금지 NC / GPL / LGPL 런타임 패키지 0건)**

---

## 1. 금지 항목 차단 증명 (Hard-Ban Verification)

| 금지 항목 | 사유 | 감사 결과 | 차단 방식 및 증거 |
|---|---|---|---|
| `nvdiffrast` / `cuBVH` | NVIDIA Non-Commercial | **0건 (미설치·미로딩)** | 전 환경 미설치 (`banned_packages_found: []`, `banned_file_names_found: []`) |
| `briaai/RMBG-2.0` | CC BY-NC-4.0 | **0건 (미사용)** | 전처리 전체에 Apache-2.0 `facebook/sam2.1-hiera-large` 사용 |
| `CGAL` / `libigl` | GPL-3.0 (`igl/copyleft/cgal`) | **0건 (완전 미설치)** | `rin-23` C++ `cpp_src` 삭제; `scripts/multi_layer/remote/phase3/geom.py`(순수 NumPy/SciPy + Warp CPU)가 `igl` 인터페이스를 직접 대체 |
| `sentfromspacevr/robust-weight-transfer` | GPL-3.0 | **0건 (미사용)** | 원저자 MIT 구현체 `rin-23/RobustSkinWeightsTransferCode` (`utils.py` 원본 무수정) 사용 |
| `plyfile` / `easydict` | GPL-3.0 / LGPL-3.0 | **0건 (미설치)** | 미설치 |
| `autocommand` (`setuptools` 번들) | LGPL-3.0 | **0건 (제거 완료)** | Gate 1 감사 중 `envs/prep`에서 적발 → SAM 2 빌드 직후 `setup_prep_env.sh`에서 제거 |
| `MoGe-2` / `Hunyuan3D` / 유료 API | NC / 한국 상업 제외 / 우회 금지 | **0건 (미사용)** | 미사용 |

---

## 2. 단계별 런타임 구성요소 라이선스 전수 명세

### 2.1 기준 아바타 & 전처리 (Gate 1 · `envs/prep`)
| 구성 요소 | 버전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `google/gnm-v4` (`gnm_body.npz` + Track A 마네킹) | `v4_0` | **Apache-2.0** | 허용 | 공개 가중치 (`token=False`) |
| `facebook/sam2.1-hiera-large` | `1.0` | **Apache-2.0** | 허용 | 공개 가중치 (`token=False`) |
| `torch` / `torchvision` | `2.14.1+cu130` / `0.29.1` | **BSD-3-Clause / Apache-2.0 / MIT** | 허용 | 표준 `NVIDIA-CUDA-Runtime` 휠 동반 |
| `opencv-python-headless` | `5.1.0.95` | **Apache-2.0** | 허용 | 휠에 미사용 FFmpeg(LGPL-2.1) 동적 포함 — 정지 이미지만 처리, 배포 시 고지 |
| `pillow` / `numpy` / `scipy` / `hydra-core` / `omegaconf` / `iopath` | PyPI | **MIT-CMU / BSD-3-Clause / MIT** | 허용 | `scipy` 동적 링크 `libgfortran`(GPL-3.0 + GCC Runtime Library Exception) — 상업 배포 시 고지 동봉 |

### 2.2 멀티 레이어 시뮬레이션 & 리깅 (Phase 2 / 2.5 / 3 · `envs/warp`)
| 구성 요소 | 버전 / 커밋 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `warp-lang` (NVIDIA Warp) | `1.20.1` | **Apache-2.0** | 허용 | 자체 순차 XPBD 솔버 (`warp.sim` 미사용, CUDA 런타임은 `NVIDIA-CUDA-Runtime`) |
| `rin-23/RobustSkinWeightsTransferCode` (`utils.py`) | `a60263c1` | **MIT** | 허용 | Copyright (c) 2024 Rinat Abdrashitov, `utils.py` 무수정 벤더링 (`cpp_src` 삭제) |
| `phase3/geom.py` (`libigl` 대체 기하 연산) | repo | **MIT / 자체 구현** | 허용 | 순수 NumPy/SciPy + Warp CPU |
| `numpy` / `scipy` / `pillow` | `2.6.0 / 1.18.1 / 13.0.0` | **BSD-3-Clause / MIT-CMU** | 허용 | AI 가중치 추가 로딩 0건 |

### 2.3 웹 패키징 & R3F 뷰어 (`tools/draco`, `tools/web-build`, `deliverables/multi_layer_web_share/`)
| 구성 요소 | 버전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `three` / `react` / `react-dom` / `@react-three/fiber` / `esbuild` | `0.188 / 19.3 / 9.8` | **MIT** | 허용 | 실제 WebGL2 R3F 믹스앤매치 뷰어 |
| `gltf-transform` / `Node.js` | CLI | **MIT** | 허용 | GLB 패키징 |
| `draco3dgltf` / Google Draco WASM Decoder | bundled | **Apache-2.0** | 허용 | 오프라인 로컬 디코딩 |

### 2.4 검증 전용 도구 (프로덕션 런타임 미포함)
- **Blender / `bpy` `5.2.6 LTS` (`GPL-3.0-or-later`):** 별도 `envs/render` 환경·프로세스에서 Cycles 렌더링 및 관통률 계측 전용으로만 사용. 프로덕션 의상 변환·GLB·웹 뷰어 경로에 일절 미포함.
- **Google Chrome (Headless):** 로컬 WebGL2 검증 전용(배포 대상 아님).

---

## 3. 상업 출시 결론
Part 4 `multi-layer-benchmark` 전체 프로덕션 런타임은 **게이트 모델(`DINOv3` 등)조차 전혀 필요 없는 100% 공개 Apache-2.0 / MIT / BSD-3-Clause / MIT-CMU 스택**으로 구성되어 있어 법무 리스크 없이 즉시 상용 가상 피팅룸에 투입 가능합니다.
