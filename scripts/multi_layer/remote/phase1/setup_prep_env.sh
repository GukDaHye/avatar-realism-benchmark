#!/usr/bin/env bash
# Isolated SAM 2 preprocessing env: /home/higgs/multi-layer-bench/envs/prep. Idempotent; no sudo, no apt.
#   ssh ... 'bash repo/scripts/multi_layer/remote/phase1/setup_prep_env.sh'
# SAM 2 comes from Meta's repository at a pinned commit; the "sam2" package on PyPI is a third-party upload.
set -euo pipefail
GB=/home/higgs/multi-layer-bench
set -a; . "$GB/.env"; set +a
export TORCH_CUDA_ARCH_LIST="9.0"
python3 -c "import sys; sys.path.insert(0, \"$GB/repo/scripts/multi_layer/remote\"); import ml_guard"
SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
P="$GB/envs/prep"

[[ -x "$P/bin/python" ]] || uv venv --python 3.12 "$P"
uv pip install --python "$P/bin/python" --index-url https://download.pytorch.org/whl/cu130 torch torchvision
uv pip install --python "$P/bin/python" setuptools wheel numpy scipy pillow opencv-python-headless huggingface_hub hydra-core iopath tqdm
SAM2_BUILD_CUDA=0 uv pip install --python "$P/bin/python" --no-build-isolation "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@$SAM2_COMMIT"
# setuptools bundles autocommand (LGPL-3.0). It is needed to build SAM 2, not to run it.
uv pip uninstall --python "$P/bin/python" setuptools wheel
"$P/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", token=False))
import torch, torchvision, sam2, cv2
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
PY
uv pip freeze --python "$P/bin/python" > "$GB/outputs/prep_env_freeze.txt"
