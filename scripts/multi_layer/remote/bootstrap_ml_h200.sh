#!/usr/bin/env bash
# Bootstrap the isolated H200 workspace. Idempotent. No sudo, no apt, nothing outside /home/higgs/multi-layer-bench.
#   bash bootstrap_ml_h200.sh
# Pre-flight state is recorded before anything is installed and never overwritten: Phase 4 cleanup compares with it.
set -euo pipefail
umask 022
# Two places only: the workspace and this lock. Every other project on this machine is off limits.

GB=/home/higgs/multi-layer-bench
MICROMAMBA_VERSION=2.10.0-1
UV_VERSION=0.14.0
BPY_VERSION=5.2.6          # the mannequin .blend was saved with 5.2.6 LTS
REAL_HOME=/home/higgs

mkdir -p "$GB"/{tools/bin,envs,cache,tmp/inputs,repo,outputs,home}

# --- 1. baseline -------------------------------------------------------------------------------------------------
if [[ ! -s "$GB/outputs/preflight_baseline.json" ]]; then
  REAL_HOME="$REAL_HOME" python3 -I - "$GB/outputs/preflight_baseline.json" <<'PY'
import fnmatch, hashlib, json, os, subprocess, sys, time
home = os.environ["REAL_HOME"]
run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
def tree(root, skip=()):
    out = []
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if not any(fnmatch.fnmatch(os.path.join(d, x), s) for s in skip)]
        out += [os.path.relpath(os.path.join(d, x), root) for x in ds + fs]
    return sorted(out)
uid = os.getuid()
# Same list as remote_isolation.foreign_ignored_patterns in specs/multi_layer/contract.json (checked by the unit tests).
FOREIGN = ['hair-bench*', 'gpu_hair*', 'hair_bench*', 'turntable-vton-bench*', 'gpu_turntable*', 'gpu_vton*', 'turntable_vton*', 'garment-tee-bench*', 'gpu_tee*', '=4.49.0']
def owned(root):
    return sorted(x for x in os.listdir(root) if os.lstat(os.path.join(root, x)).st_uid == uid)
json.dump({
    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "note": "multi-layer-bench/ did not exist before this bootstrap. Concurrent projects are not listed", "foreign_patterns": FOREIGN,
    "df_root": run("df", "-h", "/"), "df_root_used_kib": int(run("df", "--output=used", "/").split()[1]),
    "nvidia_smi": run("nvidia-smi"),
    "gpu_memory_used_mib": int(run("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").split()[0]),
    "home_entries": sorted(x for x in os.listdir(home) if not any(fnmatch.fnmatch(x, p) for p in FOREIGN)),
    "home_tree": tree(home, skip=[os.path.join(home, p) for p in ["multi-layer-bench", *FOREIGN]]),
    "cache_listing": tree(os.path.join(home, ".cache")),
    "sha256": {f: sha(os.path.join(home, f)) for f in (".bashrc", ".profile", ".bash_logout")},
    "own_files_in_tmp": owned("/tmp"), "own_files_in_var_tmp": owned("/var/tmp"),
    "missing_tools": [t for t in ("conda", "uv", "nvcc", "cmake", "ninja", "git-lfs") if not run("which", t)],
}, open(sys.argv[1], "w"), indent=1)
PY
  echo "[bootstrap] baseline recorded"
fi

# --- 2. .env: keep every line that is not ours ----------------------------------
ENV_FILE="$GB/.env"
[[ -e "$ENV_FILE" ]] || (umask 077; : > "$ENV_FILE")
NEW="$(umask 077; mktemp "$GB/tmp/env.XXXXXX")"
sed '/^# >>> multi-layer-bench >>>$/,/^# <<< multi-layer-bench <<<$/d' "$ENV_FILE" > "$NEW"
[[ ! -s "$NEW" || -z "$(tail -c1 "$NEW")" ]] || echo >> "$NEW"
cat >> "$NEW" <<ENV
# >>> multi-layer-bench >>>
# Managed by bootstrap_ml_h200.sh.
# HOME is redirected too: conda, Blender, CUDA and OptiX all write below it.
export GB=$GB
export HOME=$GB/home
export HF_HOME=$GB/cache/hf
export TORCH_HOME=$GB/cache/torch
export PIP_CACHE_DIR=$GB/cache/pip
export UV_CACHE_DIR=$GB/cache/uv
export UV_PYTHON_INSTALL_DIR=$GB/tools/python
export UV_TOOL_DIR=$GB/tools/uv-tools
export CONDA_PKGS_DIRS=$GB/cache/conda-pkgs
export MAMBA_ROOT_PREFIX=$GB/tools/micromamba
export XDG_CACHE_HOME=$GB/cache/xdg
export XDG_CONFIG_HOME=$GB/home/.config
export XDG_DATA_HOME=$GB/home/.local/share
export XDG_STATE_HOME=$GB/home/.local/state
export TMPDIR=$GB/tmp
export TRITON_CACHE_DIR=$GB/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$GB/cache/torchinductor
export MPLCONFIGDIR=$GB/cache/matplotlib
export CUDA_CACHE_PATH=$GB/cache/nv
export CUDA_CACHE_MAXSIZE=4294967296
export OPTIX_CACHE_PATH=$GB/cache/optix
export BLENDER_USER_RESOURCES=$GB/home/blender
export NUMBA_CACHE_DIR=$GB/cache/numba
export ML_STAGING_DIR=$GB/tmp/inputs
export PLAYWRIGHT_BROWSERS_PATH=$GB/cache/playwright
export npm_config_cache=$GB/cache/npm
export npm_config_userconfig=$GB/home/.npmrc
export npm_config_update_notifier=false
export TORCH_CUDA_ARCH_LIST="9.0"
export PATH=$GB/tools/bin:$GB/tools/build/bin:/usr/local/bin:/usr/bin:/bin
# <<< multi-layer-bench <<<
ENV
chmod 600 "$NEW"
mv "$NEW" "$ENV_FILE"
set -a; . "$ENV_FILE"; set +a
[[ "$HOME" == "$GB/home" ]] || { echo "[bootstrap] HOME is outside $GB" >&2; exit 3; }
if env | grep -E '=.*(hair-bench|garment-tee-bench|turntable-vton)' | cut -d= -f1 | grep .; then echo "[bootstrap] the variables above point into another project" >&2; exit 3; fi
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME" \
  "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH" "$BLENDER_USER_RESOURCES"

# --- 3. micromamba and uv (pinned, checksum verified) ---------------------------------------------------------------
if [[ "$(micromamba --version 2>/dev/null)" != "${MICROMAMBA_VERSION%-*}" ]]; then
  d="$(mktemp -d)"
  u=https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64
  curl -fsSL -o "$d/micromamba" "$u"; curl -fsSL -o "$d/sum" "$u.sha256"
  echo "$(awk '{print $1}' "$d/sum")  $d/micromamba" | sha256sum -c -
  install -m 755 "$d/micromamba" "$GB/tools/bin/micromamba"; rm -rf "$d"
fi
if [[ "$(uv --version 2>/dev/null | awk '{print $2}')" != "$UV_VERSION" ]]; then
  d="$(mktemp -d)"; t=uv-x86_64-unknown-linux-gnu.tar.gz
  u=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$t
  curl -fsSL -o "$d/$t" "$u"; curl -fsSL -o "$d/$t.sha256" "$u.sha256"
  (cd "$d" && sha256sum -c "$t.sha256")
  tar -xzf "$d/$t" -C "$d"; install -m 755 "$d"/uv-*/uv "$d"/uv-*/uvx "$GB/tools/bin/"; rm -rf "$d"
fi

# --- 4. build tools (Phase 2 CUDA extensions) and the render env ----------------------------------------------------
mm() { micromamba --no-rc -y "$@" -c conda-forge --override-channels --strict-channel-priority; }
BUILD_PKGS=(git-lfs cmake ninja nodejs=24)   # nodejs only bundles the R3F viewer
RENDER_PKGS=(python=3.13 numpy scipy pillow
  libglvnd libegl libgl libopengl libxkbcommon libxcb mesalib fonts-conda-forge
  xorg-libx11 xorg-libxi xorg-libxrender xorg-libxxf86vm xorg-libxfixes xorg-libxext xorg-libsm xorg-libice
  xorg-libxrandr xorg-libxinerama xorg-libxcursor)   # conda-forge prefixes X11 libraries with xorg-
act() { [[ -x "$1/bin/$2" ]] && echo install || echo create; }
mm "$(act "$GB/tools/build" cmake)" -p "$GB/tools/build" "${BUILD_PKGS[@]}"
mm "$(act "$GB/envs/render" python)" -p "$GB/envs/render" "${RENDER_PKGS[@]}"
uv pip install --python "$GB/envs/render/bin/python" "bpy==$BPY_VERSION" huggingface_hub opencv-python-headless trimesh scikit-image
# Cloth simulation (Phase 2). No libigl: its wheel ships GPL code.
[[ -x "$GB/envs/warp/bin/python" ]] || uv venv --python 3.12 "$GB/envs/warp"
uv pip install --python "$GB/envs/warp/bin/python" warp-lang numpy scipy pillow

# --- 5. launcher: conda libraries are visible to bpy only, not to system tools ------------------------------------
cat > "$GB/tools/bin/render-python" <<'RP'
#!/usr/bin/env bash
# Python of envs/render with the user-space X11/GL libraries that bpy needs.
R=/home/higgs/multi-layer-bench/envs/render
export LD_LIBRARY_PATH="$R/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$R/bin/python" "$@"
RP
chmod 755 "$GB/tools/bin/render-python"

# --- 6. GNM Body weights (public, Apache-2.0) ----------------------------------------------------------------------
"$GB/envs/render/bin/python" - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("google/gnm-v4", "v4_0/gnm_body.npz", token=False))
PY

# --- 7. draco-glb ---------------------------------------------------------------------------------------------------
if [[ -f "$GB/repo/scripts/multi_layer/remote/draco/setup_draco.sh" ]]; then bash "$GB/repo/scripts/multi_layer/remote/draco/setup_draco.sh"; else echo "[bootstrap] push the repo and run bootstrap again to install draco-glb" >&2; fi

# --- 8. report -----------------------------------------------------------------------------------------------------
render-python - "$GB/outputs/bootstrap_report.json" <<'PY'
import ctypes, json, os, subprocess, sys
import bpy
sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip().splitlines()[0]
libs = ["libEGL.so.1", "libGL.so.1", "libX11.so.6", "libXi.so.6", "libXrender.so.1", "libXxf86vm.so.1", "libXfixes.so.3",
        "libSM.so.6", "libxkbcommon.so.0"]
paths = {}
for n in libs:
    ctypes.CDLL(n)
maps = open("/proc/self/maps").read().split()
for n in libs:
    paths[n] = next((p for p in maps if p.startswith("/") and p.rsplit("/", 1)[-1].startswith(n.split(".so")[0] + ".so")), None)
p = bpy.context.preferences.addons["cycles"].preferences
dev = {}
for b in ("OPTIX", "CUDA"):
    try:
        p.compute_device_type = b
        p.get_devices()
        dev[b] = [d.name for d in p.devices if d.type == b]
    except TypeError as e:
        dev[b] = str(e)
r = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "cycles_devices": dev, "gl_x11_libraries": paths,
     "micromamba": sh("micromamba", "--version"), "uv": sh("uv", "--version"), "cmake": sh("cmake", "--version"),
     "ninja": sh("ninja", "--version"), "git_lfs": sh("git-lfs", "--version"),
     "envs": {e: subprocess.run(["uv", "pip", "freeze", "--python", f"{os.environ['GB']}/envs/{e}/bin/python"], capture_output=True, text=True).stdout.split("\n")[:-1] for e in ("render", "warp")}}
json.dump(r, open(sys.argv[1], "w"), indent=1)
print(json.dumps(r, indent=1))
PY
