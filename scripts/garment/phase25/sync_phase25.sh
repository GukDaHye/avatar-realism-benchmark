#!/usr/bin/env bash
# Sync this worktree with its own folder on the H200. Never deletes remote files, never touches repo/ or other tracks.
#   sync_phase25.sh push            code, specs, .claude
#   sync_phase25.sh pull <rel>      remote outputs/phase25/<rel> -> local outputs/phase25/<rel>
#   sync_phase25.sh run <cmd...>    run a command in the remote worktree with the isolated environment
set -euo pipefail
HOST="${H200_HOST:-higgs@172.30.1.212}"; W=/home/higgs/garment-bench/worktrees/garment-phase25
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RS=(rsync -a -e "ssh -o BatchMode=yes" --exclude=.git --exclude='.env*' --exclude=__pycache__ --exclude=.DS_Store)
case "${1:-}" in
  push) ssh -o BatchMode=yes "$HOST" "mkdir -p $W/outputs/phase25 $W/tmp"
        "${RS[@]}" "$ROOT/scripts" "$ROOT/specs" "$ROOT/tests" "$HOST:$W/";;
  pull) mkdir -p "$ROOT/outputs/phase25/$(dirname "${2:?}")"
        "${RS[@]}" "$HOST:$W/outputs/phase25/$2" "$ROOT/outputs/phase25/$(dirname "$2")/";;
  run)  shift; ssh -o BatchMode=yes "$HOST" "cd $W; set -a; . /home/higgs/garment-bench/.env; set +a; $*";;
  *) sed -n '2,6p' "$0"; exit 2;;
esac
