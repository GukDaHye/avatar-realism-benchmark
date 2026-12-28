#!/usr/bin/env bash
# Run ONE remote GPU command under the machine-wide exclusive lock.
#   scripts/gpu_lock.sh <command> [args...]
# The lock fd is inherited by the command, so the lock is held until every
# descendant has exited: an orphaned GPU child can never overlap the next job.
# GPU_LOCK_TIMEOUT (seconds, default 7200) bounds the wait; exit 75 on timeout.
set -euo pipefail

LOCK=/tmp/gpu_bench.lock
[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
command -v flock >/dev/null || { echo "flock not found: run this on the GPU server" >&2; exit 2; }

[[ -e "$LOCK" ]] || (umask 000; set -o noclobber; : > "$LOCK") 2>/dev/null || true
exec 9<"$LOCK"   # read-only fd: works even if another user created the file

if ! flock -x -n 9; then
  echo "[gpu_lock] waiting for $LOCK" >&2
  flock -x -w "${GPU_LOCK_TIMEOUT:-7200}" 9 || { echo "[gpu_lock] timed out" >&2; exit 75; }
fi
echo "[gpu_lock] acquired $LOCK pid=$$" >&2
export GPU_BENCH_LOCK_HELD=$$
exec "$@"
