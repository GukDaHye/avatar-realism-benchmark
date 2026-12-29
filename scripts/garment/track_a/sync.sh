#!/usr/bin/env bash
# This worktree <-> /home/higgs/garment-bench/worktrees/garment-track-a. Never touches repo/ or other tracks. push | pull <rel>
set -euo pipefail
H=higgs@172.30.1.212; R=/home/higgs/garment-bench/worktrees/garment-track-a
L="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RS=(rsync -a -e "ssh -o BatchMode=yes" --exclude=__pycache__ --exclude=.DS_Store)
case "${1:-}" in
  push) "${RS[@]}" "$L/scripts" "$L/specs" "$L/tests" "$H:$R/";;
  pull) mkdir -p "$L/$(dirname "$2")"; "${RS[@]}" "${@:3}" "$H:$R/$2" "$L/$(dirname "$2")/";;
  *) echo "push | pull <rel> [rsync options]" >&2; exit 2;;
esac
