#!/usr/bin/env bash
# Isolated TRELLIS.2 env: /home/higgs/garment-bench/envs/track_a. Idempotent; no sudo, no apt. nvdiffrast is NOT installed here on purpose.
#   ssh ... 'bash worktrees/garment-track-a/scripts/garment/remote/track_a/setup_env.sh'
# Versions follow TRELLIS.2 setup.sh (torch 2.6.0 cu124, flash-attn 2.7.3); extensions are pinned to the commits built on 2026-12-29.
set -euo pipefail
GB=/home/higgs/garment-bench
set -a; . "$GB/.env"; set +a
W=$GB/worktrees/garment-track-a; V=$W/vendor; E=$GB/envs/track_a; L=$W/logs; mkdir -p "$L"
CUMESH=12289e1062f0603f2f0d0771b02e1395d247f26f
FLEXGEMM=6dd94a859c26ee8246888502eada3dd8ad85532e
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=12

[[ -x $E/bin/nvcc ]] || micromamba --no-rc -y create -p "$E" -c conda-forge --override-channels --strict-channel-priority \
  python=3.10 pip cuda-version=12.4 cuda-toolkit libjpeg-turbo zlib eigen > "$L/conda.log" 2>&1
export CUDA_HOME=$E PATH=$E/bin:$PATH PYTHONNOUSERSITE=1
# conda-forge keeps the CUDA headers in targets/: nvcc finds them, plain g++ (cumesh, nvdiffrast) does not.
export CPATH=$E/targets/x86_64-linux/include LIBRARY_PATH=$E/targets/x86_64-linux/lib:$E/lib
PIP=(uv pip install --python "$E/bin/python")
"${PIP[@]}" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# transformers 4.57: DINOv3 needs >= 4.56, and 5.x renamed the layer list that TRELLIS.2 reads. No gradio/tensorboard/lpips: not on the inference path.
"${PIP[@]}" "numpy<2.3" imageio tqdm easydict opencv-python-headless ninja trimesh "transformers==4.57.*" accelerate zstandard pillow kornia timm \
  scipy scikit-image setuptools wheel psutil packaging einops xatlas pybind11 plyfile pandas \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
get() { [[ -d $V/$1 ]] || git clone -q "https://github.com/JeffreyXiang/$1.git" "$V/$1"; git -C "$V/$1" checkout -q "$2"; git -C "$V/$1" submodule -q update --init --recursive; }
get CuMesh $CUMESH; get FlexGEMM $FLEXGEMM
# Independent extensions build side by side.
pids=()
b() { local n=$1; shift; ("${PIP[@]}" --no-build-isolation --no-deps "$@" > "$L/build_$n.log" 2>&1 && echo "built $n" || { echo "FAILED $n"; tail -n 30 "$L/build_$n.log"; exit 1; }) & pids+=($!); }
b flash_attn flash-attn==2.7.3
b cumesh "$V/CuMesh"
b flexgemm "$V/FlexGEMM"
b ovoxel "$V/TRELLIS.2/o-voxel"
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; [[ $ok = 0 ]]
# Audit only (research and evaluation licence): built next to the env, never importable during normal runs.
if [[ ${WITH_NVDIFFRAST_EVAL:-0} = 1 && ! -d $V/nvdiffrast_eval/nvdiffrast ]]; then
  [[ -d $V/nvdiffrast_src ]] || git clone -q -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$V/nvdiffrast_src"
  "${PIP[@]}" --target "$V/nvdiffrast_eval" --no-build-isolation --no-deps "$V/nvdiffrast_src" > "$L/build_nvdiffrast_eval.log" 2>&1
fi
uv pip freeze --python "$E/bin/python" > "$W/logs/env_freeze.txt"
echo ENV_DONE
