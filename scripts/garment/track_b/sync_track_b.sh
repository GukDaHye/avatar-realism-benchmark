#!/usr/bin/env bash
# Sync this worktree with its own folder on the H200, never with repo/ or another track. Never deletes remote files.
#   sync_track_b.sh push | pull <rel>
set -euo pipefail
HOST="${H200_HOST:-higgs@172.30.1.212}"
WT=/home/higgs/garment-bench/worktrees/garment-track-b
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RS=(rsync -a -e "ssh -o BatchMode=yes" --exclude=.git --exclude='.env*' --exclude='.venv*' --exclude=__pycache__ --exclude=.DS_Store)
case "${1:-}" in
  push)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $WT/vendor $WT/outputs/track_b"
    "${RS[@]}" -z "$ROOT/scripts" "$ROOT/specs" "$ROOT/tests" "$HOST:$WT/";;
  pull)
    r="${2:?relative path}"; r="${r%/}"
    case "/$r/" in *//*|*/../*) echo "bad path: $r" >&2; exit 2;; esac
    mkdir -p "$ROOT/$(dirname "$r")"
    "${RS[@]}" "$HOST:$WT/$r" "$ROOT/$(dirname "$r")/";;
  *) sed -n '2,3p' "${BASH_SOURCE[0]}" >&2; exit 2;;
esac
