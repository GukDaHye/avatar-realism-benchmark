#!/usr/bin/env bash
# Isolated SwiftTailor env: envs/track_b, sources in vendor/, weights in cache/swifttailor. Idempotent; no sudo, no apt.
set -euo pipefail
GB=/home/higgs/garment-bench
set -a; . "$GB/.env"; set +a
WT="$GB/worktrees/garment-track-b" E="$GB/envs/track_b" C="$GB/cache/swifttailor"
ST_COMMIT=59ff6cbd99ee649a1a2cb026c002eebe7ac3f0ff
mkdir -p "$WT/vendor" "$C"
[[ -x "$E/bin/python" ]] || micromamba --no-rc -y create -p "$E" -c conda-forge --override-channels python=3.10 cairo libffi gmp mpfr
fetch_weights() (
  set -euo pipefail
  # Weights: official release parts, one folder, then linked into the places the official configs expect.
  if [[ ! -s "$C/weights/patternmaker/model.safetensors" || ! -s "$C/weights/garmentsewer/dpt.pt" ]]; then
    cd "$C"
    python3 "$WT/scripts/garment/remote/track_b/fetch_parts.py" "$C"
    cat weights.tar.part-0? | tar --no-same-owner -xf - && rm -f weights.tar.part-0?
  fi
  "$GB/envs/render/bin/python" - "$C" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("OpenGVLab/InternVL3-2B-Instruct", local_dir=sys.argv[1] + "/InternVL3-2B-Instruct", allow_patterns=["*.json", "*.py", "*.txt", "README.md"], token=False))
PY
)
fetch_weights > "$WT/outputs/track_b/setup_weights.log" 2>&1 &
WPID=$!
cd "$WT/vendor"
[[ -d garment-gen ]] || git clone -q https://github.com/Qualcomm-AI-research/garment-gen
git -C garment-gen checkout -q "$ST_COMMIT"
[[ -d GarmentCode ]] || git clone -q --depth 1 https://github.com/maria-korosteleva/GarmentCode
P="$E/bin/python"
uv pip install --python "$P" --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124
uv pip install --python "$P" --index-strategy unsafe-best-match -r garment-gen/requirements.txt
# No libGL on this server: same version of the headless wheel instead of opencv-python.
uv pip uninstall --python "$P" opencv-python
uv pip install --python "$P" --no-deps --reinstall opencv-python-headless==4.10.0.84
uv pip install --python "$P" --no-deps -e GarmentCode -e garment-gen
uv pip freeze --python "$P" > "$WT/outputs/track_b/env_freeze.txt"
wait $WPID || { tail -5 "$WT/outputs/track_b/setup_weights.log"; exit 1; }
cd "$WT/vendor/garment-gen"
ln -sfn "$C/weights" weights
mkdir -p cache; ln -sfn "$C/InternVL3-2B-Instruct" cache/InternVL3-2B-Instruct
ln -sfn ../GarmentCode GarmentCode
find -L weights cache -type f -size +1k | head -40; du -shL weights
