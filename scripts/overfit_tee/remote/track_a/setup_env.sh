#!/usr/bin/env bash
# Isolated TRELLIS.2 env for the tee: /home/higgs/garment-tee-bench/envs/trellis2. Idempotent; no sudo, no apt.
# No nvdiffrast, no RMBG-2.0, no CGAL. CuMesh is built WITHOUT its cuBVH extension (NVIDIA non-commercial code inside),
# so no such file exists in the environment: /verify searches envs/ by name, a stub at run time would not be enough.
set -euo pipefail
GB=/home/higgs/garment-tee-bench
set -a; . "$GB/.env"; set +a
if env | grep -q '=.*hair-bench'; then echo "a variable points into hair-bench" >&2; exit 3; fi
W=$GB/worktrees/track_a; V=$W/vendor; E=$GB/envs/trellis2; L=$W/logs; mkdir -p "$V" "$L"
TRELLIS2=75fbf0183001ed9876c8dbb35de6b68552ee08bd
CUMESH=12289e1062f0603f2f0d0771b02e1395d247f26f
FLEXGEMM=6dd94a859c26ee8246888502eada3dd8ad85532e
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=12

get() { [[ -d $V/$1 ]] || git clone -q "$2" "$V/$1"; git -C "$V/$1" checkout -q "$3"; }
get TRELLIS.2 https://github.com/microsoft/TRELLIS.2.git $TRELLIS2
git -C "$V/TRELLIS.2" submodule -q update --init o-voxel/third_party/eigen
get CuMesh https://github.com/JeffreyXiang/CuMesh.git $CUMESH   # submodule third_party/cubvh is deliberately not fetched
get FlexGEMM https://github.com/JeffreyXiang/FlexGEMM.git $FLEXGEMM
python3 -I - "$V" <<'PY'
import re, sys, pathlib
v = pathlib.Path(sys.argv[1])
s = v / "CuMesh/setup.py"; t = s.read_text()
if "cumesh._cubvh" in t:
    t, n = re.subn(r"    # =+\n    # cubvh\n.*?(?=    # =+\n    # xatlas)", "", t, flags=re.S)
    assert n == 1 and "cubvh" not in t
    s.write_text(t)
i = v / "CuMesh/cumesh/__init__.py"
i.write_text(i.read_text().replace("from .bvh import cuBVH\n", ""))
i = v / "CuMesh/cumesh/remeshing.py"  # its narrow-band remeshing needs cuBVH; nothing here calls it
i.write_text(i.read_text().replace("from .bvh import cuBVH\n", "cuBVH = None\n"))
(v / "CuMesh/cumesh/bvh.py").unlink(missing_ok=True)
i = v / "TRELLIS.2/o-voxel/o_voxel/__init__.py"   # postprocess imports nvdiffrast and cuBVH
i.write_text(i.read_text().replace("    postprocess,\n", ""))
(v / "TRELLIS.2/o-voxel/o_voxel/postprocess.py").unlink(missing_ok=True)
PY
grep -rn "bvh" "$V/CuMesh/cumesh" "$V/CuMesh/setup.py" || echo "CuMesh: no bvh reference left"

[[ -x $E/bin/nvcc ]] || micromamba --no-rc -y create -p "$E" -c conda-forge --override-channels --strict-channel-priority \
  python=3.10 pip cuda-version=12.4 cuda-toolkit libjpeg-turbo zlib > "$L/conda.log" 2>&1
export CUDA_HOME=$E PATH=$E/bin:$PATH PYTHONNOUSERSITE=1
# conda-forge keeps the CUDA headers in targets/: nvcc finds them, plain g++ does not.
export CPATH=$E/targets/x86_64-linux/include LIBRARY_PATH=$E/targets/x86_64-linux/lib:$E/lib
PIP=(uv pip install --python "$E/bin/python")
"${PIP[@]}" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"${PIP[@]}" "numpy<2.3" imageio tqdm opencv-python-headless ninja trimesh "transformers==4.57.*" accelerate zstandard pillow kornia timm \
  scipy scikit-image setuptools wheel psutil packaging einops pybind11 warp-lang \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
pids=()
b() { local n=$1; shift; ("${PIP[@]}" --no-build-isolation --no-deps "$@" > "$L/build_$n.log" 2>&1 && echo "built $n" || { echo "FAILED $n"; tail -n 30 "$L/build_$n.log"; exit 1; }) & pids+=($!); }
b flash_attn flash-attn==2.7.3
b cumesh "$V/CuMesh"
b flexgemm "$V/FlexGEMM"
b ovoxel "$V/TRELLIS.2/o-voxel"
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; [[ $ok = 0 ]]
# plyfile (GPL-3.0) and easydict (LGPL-3.0) are imported by TRELLIS.2; run_trellis2_tee.py brings its own replacements.
uv pip uninstall --python "$E/bin/python" plyfile easydict 2>/dev/null || true
uv pip freeze --python "$E/bin/python" > "$L/env_freeze.txt"
find "$E" \( -iname '*cubvh*' -o -iname '*nvdiffrast*' -o -iname '*cgal*' -o -iname '*rmbg*' -o -iname 'plyfile*' -o -iname 'easydict*' \) | tee "$L/banned_files.txt"
[[ ! -s $L/banned_files.txt ]] && echo "no banned file in the environment"

"$E/bin/python" - <<'PY'
from huggingface_hub import snapshot_download as g
g("microsoft/TRELLIS.2-4B", allow_patterns=["*.json", "ckpts/*", "LICENSE*", "README.md"])
g("microsoft/TRELLIS-image-large", allow_patterns=["ckpts/ss_dec_conv3d_16l8_fp16*", "LICENSE*", "README.md"])
g("facebook/dinov3-vitl16-pretrain-lvd1689m")
print("weights ready")
PY
echo ENV_DONE
