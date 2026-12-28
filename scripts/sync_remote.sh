#!/usr/bin/env bash
# Sync this repository with the remote GPU mirror. Never deletes remote files.
#   scripts/sync_remote.sh push             local repo -> remote mirror
#   scripts/sync_remote.sh pull <relpath>   remote mirror/<relpath> -> local repo/<relpath>
#   scripts/sync_remote.sh setup            create the remote project-local .venv-ai (idempotent)
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-higgs-ai@192.168.0.52}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/higgs-ai/projects/avatar-realism-benchmark}"
REMOTE_UV="${REMOTE_UV:-/home/higgs-ai/.local/bin/uv}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$REMOTE_ROOT/" in
  /home/higgs-ai/project/*|*..*) echo "refusing remote root: $REMOTE_ROOT" >&2; exit 2;;
esac

usage() { sed -n '2,5p' "${BASH_SOURCE[0]}" >&2; exit 2; }

case "${1:-}" in
  push)
    ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_ROOT'"
    rsync -az --exclude='.git' --exclude='.venv*' --exclude='.toolchain' --exclude='__pycache__' --exclude='/tmp/' \
      --exclude='.DS_Store' "$LOCAL_ROOT/" "$REMOTE_HOST:$REMOTE_ROOT/"
    echo "pushed $LOCAL_ROOT -> $REMOTE_HOST:$REMOTE_ROOT"
    ;;
  pull)
    rel="${2:-}"; rel="${rel%/}"
    [[ -n "$rel" ]] || usage
    case "/$rel/" in //*|*/../*) echo "pull path must be relative and inside the project: $rel" >&2; exit 2;; esac
    mkdir -p "$LOCAL_ROOT/$(dirname "$rel")"
    rsync -az --exclude='.venv*' --exclude='__pycache__' \
      "$REMOTE_HOST:$REMOTE_ROOT/$rel" "$LOCAL_ROOT/$(dirname "$rel")/"
    echo "pulled $rel"
    ;;
  setup)
    ssh -o BatchMode=yes "$REMOTE_HOST" "set -e; mkdir -p '$REMOTE_ROOT'; cd '$REMOTE_ROOT'
      [ -x .venv-ai/bin/python ] || '$REMOTE_UV' venv --python 3.12 .venv-ai
      '$REMOTE_UV' pip install --python .venv-ai/bin/python numpy scipy pillow
      .venv-ai/bin/python -V"
    ;;
  *) usage;;
esac
