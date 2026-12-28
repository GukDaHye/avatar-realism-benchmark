#!/usr/bin/env bash
# Create vendor/sam-3d-body and .venv-sam3d in the Track B remote mirror. Idempotent. Runs on the GPU server.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
UV="${REMOTE_UV:-/home/higgs-ai/.local/bin/uv}"
SAM3D_COMMIT=b5c765a0d89d789985e186d396315e7590887b94
DETECTRON2_COMMIT=a1ce2f9
MOGE_COMMIT="${MOGE_COMMIT:-7ff472ddecc2f05fa2efc5396337b3e0de5f7247}"
PY="$ROOT/.venv-sam3d/bin/python"
case "$ROOT" in *-track-b) ;; *) echo "refusing to run outside the track-b mirror: $ROOT" >&2; exit 2;; esac
cd "$ROOT"

mkdir -p vendor outputs/track_b
[ -d vendor/sam-3d-body/.git ] || git clone -q https://github.com/facebookresearch/sam-3d-body vendor/sam-3d-body
git -C vendor/sam-3d-body checkout -q "$SAM3D_COMMIT"

if [ ! -f .venv-sam3d/.ready ]; then
  [ -x "$PY" ] || "$UV" venv --python 3.11 .venv-sam3d
  "$UV" pip install --python "$PY" "setuptools<80" wheel ninja
  # cu128 wheels carry sm_120 kernels (RTX 5080, Blackwell).
  "$UV" pip install --python "$PY" torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  # Do NOT install the "mhr" package: MHRHead would then ignore the checkpoint's mhr_model.pt.
  "$UV" pip install --python "$PY" pytorch-lightning pyrender opencv-python-headless yacs scikit-image einops \
    timm dill pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils webdataset networkx==3.2.1 \
    roma joblib seaborn wandb appdirs cython jsonlines pytest xtcocotools loguru optree fvcore pycocotools \
    tensorboard huggingface_hub braceexpand omegaconf cloudpickle trimesh scipy matplotlib
  # The server has no C++ compiler and detectron2 has none prebuilt: use a project-local conda-forge g++
  # (libstdc++, the same C++ ABI as the torch wheels; zig/libc++ would not match).
  if ! command -v g++ >/dev/null; then
    if [ ! -x .toolchain/env/bin/x86_64-conda-linux-gnu-g++ ]; then
      mkdir -p .toolchain
      curl -sfL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 \
        -o .toolchain/micromamba
      chmod +x .toolchain/micromamba
      MAMBA_ROOT_PREFIX="$ROOT/.toolchain/root" .toolchain/micromamba create -y -q -p "$ROOT/.toolchain/env" \
        -c conda-forge gxx_linux-64=13
    fi
    export CC="$ROOT/.toolchain/env/bin/x86_64-conda-linux-gnu-gcc" CXX="$ROOT/.toolchain/env/bin/x86_64-conda-linux-gnu-g++"
  fi
  FORCE_CUDA=0 CUDA_VISIBLE_DEVICES="" "$UV" pip install --python "$PY" --no-build-isolation --no-deps \
    "git+https://github.com/facebookresearch/detectron2.git@$DETECTRON2_COMMIT"
  "$UV" pip install --python "$PY" "git+https://github.com/microsoft/MoGe.git@$MOGE_COMMIT"
  touch .venv-sam3d/.ready
fi
# Public MHR rig (Apache-2.0, facebookresearch/MHR release), used ONLY by tests/test_track_b_units.py.
# Avatars always use the mhr_model.pt that ships with the gated SAM 3D Body checkpoint.
if [ ! -f tmp/mhr_public/assets/mhr_model.pt ]; then
  mkdir -p tmp/mhr_public
  curl -sfL -o tmp/mhr_public/assets.zip https://github.com/facebookresearch/MHR/releases/download/v1.2.2/assets.zip
  (cd tmp/mhr_public && "$PY" -I -c "import zipfile; zipfile.ZipFile('assets.zip').extract('assets/mhr_model.pt')")
  rm tmp/mhr_public/assets.zip
fi
"$UV" pip freeze --python "$PY" > outputs/track_b/venv_sam3d_freeze.txt
echo "env ready: $("$PY" -V)"
