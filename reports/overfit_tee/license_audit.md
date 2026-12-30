# Commercial License Audit — `overfit-tee-benchmark`

> **감사자:** Orchestrator & Verifier (Neon)  
> **감사 범위:** Gate 1 (`SAM 2.1`), Phase 2 Track C (`Warp XPBD`), Phase 2 Track A (`TRELLIS.2-4B` NC-Free), Phase 2.5 (`rin-23` MIT RWT + `Warp XPBD`), Phase 3 (`deliverables/overfit_tee_web_share/`) — **실제 설치 환경 파일 트리 + 런타임 `sys.modules` 전수 조사**  
> **최종 판정:** **PURE COMMERCIAL STACK PASS (금지 NC / GPL / 한국 상업 제외 패키지 런타임 0건)**

---

## 1. 금지 항목 차단 증명 (Hard-Ban Verification)

| 금지 항목 | 사유 | 감사 결과 | 차단 방식 및 증거 |
|---|---|---|---|
| `nvdiffrast` | NVIDIA Non-Commercial | **0건 (미설치·미로딩)** | 미설치; Track A UV 래스터화는 순수 PyTorch `uv_bake.py` 사용 (`license_audit_track_a.json`) |
| `cuBVH` (`CuMesh/third_party/cubvh`) | NVIDIA Instant-NGP Non-Commercial | **0건 (미설치·미로딩)** | 서브모듈 미다운로드, `setup.py` 확장 삭제, `cumesh/bvh.py` 삭제 |
| `briaai/RMBG-2.0` | CC BY-NC-4.0 | **0건 (미캐시·미로딩)** | `trellis2.pipelines.rembg` 스텁 교체; 전처리는 Apache-2.0 `SAM 2.1` 사용 |
| `CGAL` (및 `libigl` 내 `igl/copyleft/cgal`) | GPL-3.0 | **0건 (완전 제거)** | Phase 2.5 감사 중 PyPI `libigl 2.6.3` 휠 내부의 `igl/copyleft/cgal` 경로를 적발 → **`libigl` 완전 삭제 & uv 캐시 제거**, 순수 NumPy/SciPy + Warp CPU `geom.py`로 대체(가중치 오차 ≤ `0.00016`) |
| `sentfromspacevr/robust-weight-transfer` | GPL-3.0 | **0건 (미사용)** | 원저자 MIT 구현체 `rin-23/RobustSkinWeightsTransferCode` (`utils.py` 원본)로 완전 교체 |
| `plyfile` / `easydict` (Track A 숨은 의존성) | GPL-3.0-or-later / LGPL-3.0-only | **0건 (완전 제거)** | `o_voxel`/`TRELLIS.2` 기동 시 로딩 적발 → 빈 스텁 & 20줄 자체 클래스로 대체 후 제거(Seed 42 비트 동일성 검증 완료) |
| `MoGe-2` / `Hunyuan3D` / 유료 외부 API | CC BY-NC-SA / 한국 상업 제외 / 우회 금지 | **0건 (미사용)** | 전 트랙 미사용 |

---

## 2. 단계별 런타임 패키지·가중치 라이선스 전수 명세

### 2.1 Gate 1 — 전처리 (`envs/prep`)
| 구성 요소 | 버전 / 리비전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `facebook/sam2.1-hiera-large` (코드 & 가중치) | HF `main` | **Apache-2.0** | 허용 | 흰 옷-밝은 배경 세그멘테이션 |
| `torch` / `torchvision` | `2.6+cu124` | **BSD-3-Clause** | 허용 | 표준 CUDA 런타임 휠(`NVIDIA-CUDA-Runtime`) 동반 |
| `opencv-python-headless` | `5.x` | **Apache-2.0** | 허용 | 휠에 미사용 FFmpeg(LGPL-2.1) 동적 포함 — 정지 이미지만 처리, 비디오 코덱 미호출 |
| `Pillow` | `12.x / 13.x` | **MIT-CMU** | 허용 | 계약 화이트리스트 승인 완료 |
| `numpy` / `scipy` | `2.x / 1.15+` | **BSD-3-Clause** | 허용 | OpenBLAS(BSD-3-Clause), 동적 링크 `libgfortran`(GPL-3.0 + GCC Runtime Library Exception) — 상업 배포 시 고지문 동봉 |

### 2.2 Phase 2 — Track C (`envs/warp`) · **최종 채택 주력 스택**
| 구성 요소 | 버전 / 리비전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `google/gnm-v4` (`gnm_body.npz` + Track A 마네킹) | `v4_0` | **Apache-2.0** | 허용 | 기준 마네킹 |
| `warp-lang` (NVIDIA Warp) | `1.20.1` | **Apache-2.0** | 허용 | 자체 XPBD 솔버 구동 (`warp.sim` 미사용, CUDA 런타임은 `NVIDIA-CUDA-Runtime`) |
| `numpy` / `scipy` / `pillow` | `2.6.0 / 1.18.1 / 13.0.0` | **BSD-3-Clause / MIT-CMU** | 허용 | 외부 AI 가중치 0건 로딩 |
| `gltf-transform` / `draco3dgltf` / `Node.js` | CLI | **MIT / Apache-2.0 / MIT** | 허용 | Draco GLB 패키징 |

### 2.3 Phase 2 — Track A (`envs/trellis2`) · **보조 Fallback 비교군**
| 구성 요소 | 버전 / 리비전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `microsoft/TRELLIS.2-4B` (코드 & 가중치) | `af44b45f` | **MIT** | 허용 | NC 3종(`nvdiffrast`, `cuBVH`, `RMBG-2.0`) 및 `plyfile`/`easydict` 제거 |
| `microsoft/TRELLIS-image-large` (`ss_dec_conv3d`) | `25e0d31f` | **MIT** | 허용 | Sparse structure decoder |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | `ea8dc286` | **DINOv3 License** | **조건부 상업 허용** | Meta 커스텀 상업 허용 라이선스 — 재배포 시 라이선스 원문 동봉 및 수출통제/군사 용도 제한 준수 필수 |
| `O-Voxel` / `CuMesh` (no BVH) / `FlexGEMM` / `trimesh` | local build | **MIT** | 허용 | `Eigen` 헤더(`MPL-2.0`) 포함 |
| `flash-attn` | `2.7.3` | **BSD-3-Clause** | 허용 | H200 `sm_90` 빌드 |
| `transformers` / `accelerate` / `safetensors` / `huggingface_hub` | PyPI | **Apache-2.0** | 허용 | 표준 추론 스택 |

### 2.4 Phase 2.5 — 동적 물리 (`envs/phase25`)
| 구성 요소 | 버전 / 리비전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `rin-23/RobustSkinWeightsTransferCode` (`utils.py`) | `a60263c1` | **MIT** | 허용 | Copyright (c) 2024 Rinat Abdrashitov — 원본 무수정 벤더링 |
| `phase25/geom.py` (`libigl` 대체 기하 연산) | repo | **MIT / 자체 구현** | 허용 | `libigl`(CGAL 포함) 제거 후 순수 NumPy/SciPy + Warp CPU 구현 |
| `warp-lang` | `1.20.1` | **Apache-2.0** | 허용 | 64×24 서브스텝 GPU XPBD → `int16` 버텍스 캐시 |
| `three` / `react` / `react-dom` / `@react-three/fiber` / `esbuild` | `0.188 / 19.3 / 9.8` | **MIT** | 허용 | 실제 WebGL2 R3F 재생 및 계측 |

### 2.5 Phase 3 — 동료 공유 단독 웹 패키지 (`deliverables/overfit_tee_web_share/`)
| 구성 요소 | 버전 | 라이선스 | 상업 서비스 여부 | 비고 |
|---|---|---|---|---|
| `@google/model-viewer` (`vendor/model-viewer.min.js`) | `4.4.0` | **Apache-2.0** | 허용 | `vendor/LICENSE.model-viewer.txt` 동봉 |
| Google Draco WASM Decoder (`vendor/draco/`) | bundled | **Apache-2.0** | 허용 | 오프라인 로컬 디코딩(외부 CDN 차단 검증 완료) |

### 2.6 검증 전용 도구 (프로덕션 런타임 미포함)
- **Blender / `bpy` `5.2.6 LTS` (`GPL-3.0-or-later`):** 오프라인 `/verify` Cycles 렌더링 및 메트릭 측정 전용(별도 `envs/render` 프로세스). 프로덕션 `.glb` 생성·추론·웹 재생 경로에 일절 포함되지 않으며, 상용 배포 시 제외됩니다.
- **Google Chrome (Headless):** 로컬 WebGL2 시각 검증 전용(배포 대상 아님).

---

## 3. 상용 서비스 출시 전 체크리스트
1. **Track C + Physics 1/2 채택 시:** `DINOv3` 커스텀 라이선스조차 불필요하며, 전체 런타임이 순수 **Apache-2.0 / MIT / BSD-3-Clause / MIT-CMU**로 구성되어 법무 리스크가 사실상 0입니다.
2. **오픈소스 고지문(THIRD_PARTY_NOTICES) 포함 대상:** `rin-23/RobustSkinWeightsTransferCode` (MIT), `warp-lang` (Apache-2.0), `facebook/sam2.1-hiera-large` (Apache-2.0), `google/gnm-v4` (Apache-2.0), `@google/model-viewer` + `Draco` (Apache-2.0), `three.js`/`R3F` (MIT), `scipy` 동적 링크 `libgfortran` GCC Runtime Exception 고지.
3. **Track A를 보조 Fallback으로 채택할 경우:** `facebook/dinov3-vitl16-pretrain-lvd1689m`의 `LICENSE.md` 원문과 출처 표시를 배포 패키지에 포함해야 합니다.
