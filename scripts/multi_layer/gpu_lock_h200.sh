#!/usr/bin/env bash
# Run ONE GPU command on the H200 under the exclusive multi-layer lock, with the isolated environment.
#   scripts/multi_layer/gpu_lock_h200.sh <command> [args...]
# The lock fd is inherited, so the lock is held until every descendant has exited.
# GPU_LOCK_TIMEOUT (seconds, default 7200) bounds the wait; exit 75 on timeout.
# Other projects have their own locks: this one serialises multi-layer jobs only, so timings can still include foreign load.
set -euo pipefail

LOCK=/tmp/gpu_multilayer.lock
ENV_FILE=/home/higgs/multi-layer-bench/.env
[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE: run bootstrap_ml_h200.sh on the H200" >&2; exit 2; }
set -a; . "$ENV_FILE"; set +a
[[ "$HOME" == /home/higgs/multi-layer-bench/* ]] || { echo "[gpu_lock] refusing to run: HOME is outside the workspace" >&2; exit 3; }
if env | grep -Eq '=.*(hair-bench|garment-tee-bench|turntable-vton)'; then echo "[gpu_lock] refusing to run: a variable points into another project" >&2; exit 3; fi

[[ -e "$LOCK" ]] || (umask 000; set -o noclobber; : > "$LOCK") 2>/dev/null || true
exec 9<"$LOCK"
if ! flock -x -n 9; then
  echo "[gpu_lock] waiting for $LOCK" >&2
  flock -x -w "${GPU_LOCK_TIMEOUT:-7200}" 9 || { echo "[gpu_lock] timed out" >&2; exit 75; }
fi
echo "[gpu_lock] acquired $LOCK pid=$$" >&2
export GPU_ML_LOCK_HELD=$$
exec "$@"
