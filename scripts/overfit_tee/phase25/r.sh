#!/usr/bin/env bash
# r.sh '<command>'   run on the H200 in the phase25 repo, always with the isolated .env
exec ssh -o BatchMode=yes "${H200_HOST:-higgs@172.30.1.212}" "set -a; . /home/higgs/garment-tee-bench/.env; set +a; export PY=\$GB/envs/phase25/bin/python O=\$GB/outputs/phase25 H=scripts/overfit_tee/remote/phase25; mkdir -p \$GB/worktrees/phase25/repo; cd \$GB/worktrees/phase25/repo && $1"
