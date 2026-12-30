#!/usr/bin/env bash
# Copy code and specs of this worktree to /home/higgs/garment-tee-bench/worktrees/track_c/repo. Never deletes anything.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
rsync -az --relative -e "ssh -o BatchMode=yes" --exclude=__pycache__ --exclude=.DS_Store --exclude=dist scripts specs "${H200_HOST:-higgs@172.30.1.212}:/home/higgs/garment-tee-bench/worktrees/track_c/repo/"
