# Sourced on the H200 before any command. Everything that writes stays in the project folder; tools of garment-tee-bench are only read.
export R=/home/higgs/trackc-compare-bench TOOLS=/home/higgs/garment-tee-bench
export HOME=$R/home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/home/.cache XDG_CONFIG_HOME=$R/home/.config PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=$R/tmp
[ -f "$R/outputs/preflight_baseline.json" ] || { echo "no preflight baseline" >&2; exit 3; }
NODE=$TOOLS/tools/build/bin/node; PY="$TOOLS/envs/render/bin/python -B"
cd "$R/work"
