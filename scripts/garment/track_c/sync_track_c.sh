#!/usr/bin/env bash
# Track C sync: this worktree <-> /home/higgs/garment-bench/worktrees/garment-track-c only. Never deletes remote files.
#   sync_track_c.sh push | pull <path relative to the worktree>
set -euo pipefail
HOST="${H200_HOST:-higgs@172.30.1.212}"
W=/home/higgs/garment-bench/worktrees/garment-track-c
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RS=(rsync -a -e "ssh -o BatchMode=yes" --exclude=__pycache__ --exclude=.DS_Store --exclude='.env*')
case "${1:-}" in
  push) ssh -o BatchMode=yes "$HOST" "mkdir -p $W"
        "${RS[@]}" "$ROOT/scripts" "$ROOT/specs" "$ROOT/tests" "$ROOT/CLAUDE.md" "$HOST:$W/";;
  pull) case "/${2:?path}/" in */../*) exit 2;; esac
        mkdir -p "$ROOT/$(dirname "$2")"; "${RS[@]}" "$HOST:$W/$2" "$ROOT/$(dirname "$2")/";;
  *) sed -n '2,3p' "${BASH_SOURCE[0]}"; exit 2;;
esac
