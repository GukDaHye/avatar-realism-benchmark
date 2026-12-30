#!/usr/bin/env bash
# Track A code -> its own copy on the H200 (worktrees/track_a/repo), so that Track C can run at the same time.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
D=/home/higgs/garment-tee-bench/worktrees/track_a/repo
ssh -o BatchMode=yes higgs@172.30.1.212 "mkdir -p $D"
rsync -a -e "ssh -o BatchMode=yes" --exclude=.git --exclude=__pycache__ --exclude=.DS_Store scripts specs tests "higgs@172.30.1.212:$D/"
