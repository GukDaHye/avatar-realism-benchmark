#!/usr/bin/env bash
# Sync this repository with /home/higgs/multi-layer-bench/repo on the H200. Never deletes remote files.
#   scripts/multi_layer/sync_h200.sh bootstrap        copy bootstrap_ml_h200.sh and run it (first)
#   scripts/multi_layer/sync_h200.sh push             code, specs, tests, assets/avatar, the 6 input photos
#   scripts/multi_layer/sync_h200.sh stage-mannequin  canonical mannequin and landmarks -> outputs/mannequin (checked)
#   scripts/multi_layer/sync_h200.sh push-path <rel>  one file or directory
#   scripts/multi_layer/sync_h200.sh pull <rel>       remote repo/<rel> -> local repo/<rel>
# outputs/ is not part of push: local copies would overwrite newer remote results.
set -euo pipefail

HOST="${H200_HOST:-higgs@172.30.1.212}"
GB=/home/higgs/multi-layer-bench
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
  bootstrap)
    "${SSH[@]}" "$HOST" "mkdir -p $GB/tools"
    "${RS[@]}" "$ROOT/scripts/multi_layer/remote/bootstrap_ml_h200.sh" "$HOST:$GB/tools/"
    "${SSH[@]}" "$HOST" "cd $GB && bash tools/bootstrap_ml_h200.sh";;
  push)
    "${SSH[@]}" "$HOST" "mkdir -p $GB/repo"
    cd "$ROOT"
    "${RS[@]}" -z --relative scripts specs tests assets/avatar assets/samples/tee_lettering_{front,back}.jpg assets/samples/{bottom,jacket}_{front,back}.png "$HOST:$GB/repo/"
    echo "pushed code, specs, tests, avatar and 6 photos -> $HOST:$GB/repo";;
  stage-mannequin)
    # The Part 2 preset files are derived from the same frozen mesh; stage_mannequin.py proves that before anything uses them.
    "${SSH[@]}" "$HOST" "mkdir -p $GB/outputs/mannequin"
    "${RS[@]}" "$ROOT"/outputs/mannequin/{mannequin_landmarks.json,mannequin_presets.npz,gnm_mannequin_base.glb} "$HOST:$GB/outputs/mannequin/"
    "${SSH[@]}" "$HOST" "set -a; . $GB/.env; set +a; render-python $GB/repo/scripts/multi_layer/remote/stage_mannequin.py";;
  push-path)
    r="$(rel "${2:-}")"
    "${SSH[@]}" "$HOST" "mkdir -p '$GB/repo/$(dirname "$r")'"
    "${RS[@]}" "$ROOT/$r" "$HOST:$GB/repo/$(dirname "$r")/"; echo "pushed $r";;
  pull)
    r="$(rel "${2:-}")"
    mkdir -p "$ROOT/$(dirname "$r")"
    "${RS[@]}" "$HOST:$GB/repo/$r" "$ROOT/$(dirname "$r")/"; echo "pulled $r";;
  *) usage;;
esac
