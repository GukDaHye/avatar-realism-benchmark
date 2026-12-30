#!/usr/bin/env bash
# sync_phase25.sh push         code and specs -> worktrees/phase25/repo on the H200 (never deletes)
# sync_phase25.sh pull <rel>   outputs/phase25/<rel> -> outputs/overfit_tee/phase25/<rel>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
HOST="${H200_HOST:-higgs@172.30.1.212}"; GB=/home/higgs/garment-tee-bench; RS=(rsync -az -e "ssh -o BatchMode=yes" --exclude=__pycache__ --exclude=.DS_Store)
case "${1:-}" in
  push) ssh -o BatchMode=yes "$HOST" "mkdir -p $GB/worktrees/phase25/repo $GB/outputs/phase25/work"
        "${RS[@]}" --exclude=dist --relative scripts specs "$HOST:$GB/worktrees/phase25/repo/";;
  pull) mkdir -p "outputs/overfit_tee/phase25/$(dirname "$2")"; "${RS[@]}" "$HOST:$GB/outputs/phase25/$2" "outputs/overfit_tee/phase25/$(dirname "$2")/";;
  *) sed -n 2,3p "$0"; exit 2;;
esac
