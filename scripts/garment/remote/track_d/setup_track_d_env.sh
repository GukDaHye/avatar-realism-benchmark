#!/usr/bin/env bash
# Isolated SAM 3D Objects env: /home/higgs/garment-bench/envs/track_d. Idempotent; no sudo, no apt. Run it on the H200.
# Base = the official environments/default.yml (Python 3.11, CUDA 12.1 compiler, gcc 12.4). Python packages = the official pins of
# everything that the inference path imports; training, notebook and cloud packages of requirements.txt are left out.
set -euo pipefail
GB=/home/higgs/garment-bench
set -a; . "$GB/.env"; set +a
WT="$GB/worktrees/garment-track-d"
SRC="$WT/vendor/sam-3d-objects"
P="$GB/envs/track_d"
LOG="$WT/logs"; W="$WT/build/wheels"
SAM3D_COMMIT=f91db411c50efee93d8db7aeb323885650f6f722
# Own package cache: micromamba locks a cache for the whole download, and parallel tracks would wait for each other.
export CONDA_PKGS_DIRS="$GB/cache/conda-pkgs-track-d" TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=12 CUDA_HOME="$P" CONDA_PREFIX="$P" FORCE_CUDA=1 PYTHONNOUSERSITE=1
mkdir -p "$LOG" "$W"
[[ -d "$SRC/.git" ]] || git clone -q https://github.com/facebookresearch/sam-3d-objects "$SRC"
git -C "$SRC" checkout -q "$SAM3D_COMMIT"

[[ -x "$P/bin/nvcc" ]] || micromamba create -y -q -p "$P" -f "$SRC/environments/default.yml"
# Open3D links libGL.so.1, which the server does not have.
[[ -e "$P/lib/libGL.so.1" ]] || micromamba install -y -q -p "$P" -c conda-forge --freeze-installed libgl libegl
export PATH="$P/bin:$PATH" CC="$P/bin/x86_64-conda-linux-gnu-gcc" CXX="$P/bin/x86_64-conda-linux-gnu-g++"
# conda-forge keeps the CUDA headers in targets/; "conda activate" would add them for the host compiler.
export CPATH="$P/targets/x86_64-linux/include:$P/include" LIBRARY_PATH="$P/targets/x86_64-linux/lib:$P/lib"
PIP=(uv pip install --python "$P/bin/python")
"${PIP[@]}" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"${PIP[@]}" "numpy<2" "setuptools<80" wheel ninja packaging psutil \
  hydra-core==1.3.2 omegaconf==2.3.0 lightning==2.3.3 timm==0.9.16 optree==0.14.1 astor==0.8.1 easydict==1.13 loguru==0.7.2 \
  opencv-python-headless==4.9.0.80 open3d==0.18.0 igraph==0.11.8 pymeshfix==0.17.0 xatlas==0.0.9 roma==1.5.1 rootutils==1.0.7 \
  spconv-cu121==2.3.8 seaborn==0.13.2 plotly pyvista plyfile imageio imageio-ffmpeg trimesh scipy safetensors einops einops-exts==0.0.4 \
  fvcore==0.1.5.post20221221 iopath gradio==5.49.0 "huggingface-hub<1.0" pip-licenses \
  "MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
"${PIP[@]}" kaolin==0.17.0 --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html

# MoGe pulls the GUI build of OpenCV, which needs a system libGL; both builds own the same cv2 folder, so remove both first.
if uv pip show -q --python "$P/bin/python" opencv-python 2>/dev/null; then
  uv pip uninstall --python "$P/bin/python" opencv-python opencv-python-headless
  "${PIP[@]}" opencv-python-headless==4.9.0.80
fi

# CUDA extensions, built side by side.
build() { # name, requirement
  ls "$W/$1".ok >/dev/null 2>&1 && return 0
  uv pip install --python "$P/bin/python" --no-build-isolation --no-deps "$2" > "$LOG/build_$1.log" 2>&1 && touch "$W/$1.ok"
}
build pytorch3d "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47" & a=$!
build flash_attn "flash_attn==2.8.3" & b=$!
build gsplat "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7" & c=$!
fail=0; for j in $a $b $c; do wait $j || fail=1; done
[[ $fail == 0 ]] || { tail -n 25 "$LOG"/build_*.log; exit 1; }
# The official patch downloads one file from a hydra fork (hydra PR 2863). On 2026-12-29 that URL returned 404. Inference works without it.
"$P/bin/python" "$SRC/patching/hydra" 2>/dev/null || echo "official hydra patch unavailable (URL gone): stock hydra 1.3.2 is used"
uv pip freeze --python "$P/bin/python" > "$WT/outputs/track_d/env_freeze.txt"
echo "env ready"
