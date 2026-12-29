#!/usr/bin/env bash
# Sync this repository with /home/higgs/garment-bench/repo on the H200. Never deletes remote files.
#   scripts/garment/sync_h200.sh push                code, specs and assets (with gnm_mannequin.blend when present)
#   scripts/garment/sync_h200.sh push-path <rel>     one file or directory, e.g. outputs/preprocessed
#   scripts/garment/sync_h200.sh pull <rel>          remote repo/<rel> -> local repo/<rel>
#   scripts/garment/sync_h200.sh bootstrap           copy bootstrap_h200.sh and run it
# outputs/ is not part of push: local copies would overwrite newer remote results.
set -euo pipefail

HOST="${H200_HOST:-higgs@172.30.1.212}"
GB=/home/higgs/garment-bench
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SSH=(ssh -o BatchMode=yes)
RS=(rsync -a -e "ssh -o BatchMode=yes" --exclude=.git --exclude='.env*' --exclude='.venv*' --exclude=__pycache__ --exclude=.DS_Store)

usage() { sed -n '2,8p' "${BASH_SOURCE[0]}" >&2; exit 2; }
rel() {
  local r="${1:-}"; r="${r%/}"
  [[ -n "$r" ]] || usage
  case "/$r/" in //*|*/../*|*/./*) echo "path must be relative and inside the repository: $r" >&2; exit 2;; esac
  printf %s "$r"
}

case "${1:-}" in
  push)
    "${SSH[@]}" "$HOST" "mkdir -p $GB/repo"
    # Photos of people from the previous benchmark are not needed here and stay local.
    "${RS[@]}" -z --exclude=/outputs/ --exclude=/tmp/ --exclude=/.toolchain/ --exclude='/assets/samples/test_*' \
      "$ROOT/" "$HOST:$GB/repo/"
    [[ -f "$ROOT/assets/avatar/gnm_mannequin.blend" ]] || echo "warning: assets/avatar/gnm_mannequin.blend is missing locally" >&2
    echo "pushed $ROOT -> $HOST:$GB/repo";;
  push-path)
    r="$(rel "${2:-}")"
    "${SSH[@]}" "$HOST" "mkdir -p '$GB/repo/$(dirname "$r")'"
    "${RS[@]}" "$ROOT/$r" "$HOST:$GB/repo/$(dirname "$r")/"; echo "pushed $r";;
  pull)
    r="$(rel "${2:-}")"
    mkdir -p "$ROOT/$(dirname "$r")"
    "${RS[@]}" "$HOST:$GB/repo/$r" "$ROOT/$(dirname "$r")/"; echo "pulled $r";;
  bootstrap)
    "${SSH[@]}" "$HOST" "mkdir -p $GB/tools"
    "${RS[@]}" "$ROOT/scripts/garment/remote/bootstrap_h200.sh" "$HOST:$GB/tools/"
    "${SSH[@]}" "$HOST" "cd $GB && bash tools/bootstrap_h200.sh";;
  *) usage;;
esac
