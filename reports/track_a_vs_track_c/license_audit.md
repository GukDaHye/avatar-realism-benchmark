# Commercial License Audit — Track A (Baseline) vs Track C

> **감사자:** Orchestrator & Verifier (Neon)  
> **판정:** **양 트랙 모두 금지 NC/GPL 런타임 0건 PASS — 단, 상업 배포 편의성에서는 100% 공개 Apache-2.0/MIT/BSD 스택인 Track C가 절대 우위**

| 비교 축 | Track A (`TRELLIS.2-4B 1024³` NC-Free · 기준선) | Track C (`GNM 패턴 + NVIDIA Warp XPBD + rin-23 MIT RWT`) |
|---|---|---|
| **세그멘테이션** | `facebook/sam2.1-hiera-large` (**Apache-2.0**, 공개) | `facebook/sam2.1-hiera-large` (**Apache-2.0**, 공개) |
| **3D 생성 / 시뮬레이션 엔진** | `microsoft/TRELLIS.2-4B` (**MIT**), `O-Voxel`/`CuMesh`/`FlexGEMM` (**MIT**) | 자체 패턴 코드 (**MIT**) + `warp-lang` (**Apache-2.0**) |
| **게이트/커스텀 모델 가중치** | **`facebook/dinov3-vitl16-pretrain-lvd1689m` (Meta DINOv3 커스텀 상업 라이선스 — 게이트 승인·원문 동봉·수출통제 조항 준수 필수)** | **0건 (게이트 모델 불필요!)** |
| **스킨 가중치 전이 (24f)** | 미적용 (정지 포즈 전용) | `rin-23/RobustSkinWeightsTransferCode` (**MIT**) + 순수 NumPy/SciPy `geom.py` (**BSD-3-Clause**) |
| **웹 패키징 & 뷰어** | `gltf-transform` (**MIT**), `draco3dgltf` (**Apache-2.0**), `three`/`R3F` (**MIT**) | 좌동 + `@google/model-viewer` (**Apache-2.0**) |
| **금지 NC/GPL 차단 검증** | `nvdiffrast`(NC), `cuBVH`(NC), `RMBG-2.0`(CC BY-NC), `plyfile`(GPL), `easydict`(LGPL) **전면 제거 실증** | `nvdiffrast`, `cuBVH`, `RMBG-2.0`, `CGAL`, `libigl`(내부 `igl/copyleft/cgal` 포함), `sentfromspacevr`(GPL-3.0), `autocommand`(LGPL-3.0) **전면 제거·미설치 (44,135 파일 스캔 0건)** |
| **검증 전용 (프로덕션 미포함)** | `bpy 5.2.6` (GPL-3.0, 별도 `envs/render` 오프라인 검증 전용) | 좌동 |
| **상업 배포 리스크 등급** | **중간 (조건부 허용 — DINOv3 라이선스 관리 필요)** | **최저 (100% 공개 Apache-2.0 / MIT / BSD / MIT-CMU)** |

> 세부 패키지별 버전 및 `sys.modules` 원시 감사 기록은 [`reports/overfit_tee/license_audit.md`](../overfit_tee/license_audit.md) 및 [`reports/multi_layer/license_audit.md`](../multi_layer/license_audit.md)를 승계·통합했습니다.
