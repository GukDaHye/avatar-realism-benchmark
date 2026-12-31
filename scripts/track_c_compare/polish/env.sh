# Sourced on the H200 before every command. All writes stay in $R; the environments of garment-tee-bench are only read (python -B).
R=/home/higgs/trackc-polish-bench
export HOME=$R/home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/home/.cache XDG_CONFIG_HOME=$R/home/.config XDG_DATA_HOME=$R/home/.local/share PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$R/tmp PIP_CACHE_DIR=$R/cache/pip UV_CACHE_DIR=$R/cache/uv \
  CUDA_CACHE_PATH=$R/cache/nv OPTIX_CACHE_PATH=$R/cache/optix WARP_CACHE_PATH=$R/cache/warp BLENDER_USER_RESOURCES=$R/home/blender TORCH_CUDA_ARCH_LIST="9.0"
[ -f "$R/outputs/preflight_baseline.json" ] || { echo "no preflight baseline" >&2; exit 3; }
mkdir -p $R/cache/{nv,optix,warp,pip,uv} $R/home/blender
mkdir -p $R/tools                                                     # links to read-only tools, so that no variable names another project
for _p in envs/warp envs/render tools/build tools/draco; do [ -e "$R/tools/$(basename $_p)" ] || ln -s /home/higgs/garment-tee-bench/$_p "$R/tools/$(basename $_p)"; done
WPY="$R/tools/warp/bin/python -B"; NODE="$R/tools/build/bin/node"; RPY="env LD_LIBRARY_PATH=$R/tools/render/lib $R/tools/render/bin/python -B"
gpu() { local L=/tmp/gpu_trackc_polish.lock; [ -e $L ] || (umask 000; : > $L); flock -x $L "$@"; }
unset _p
cd "$R/work"
