#!/bin/bash
# Local: push, run Gate 1 on the H200, pull the results. Usage: scripts/overfit_tee/phase1/run_gate1.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
scripts/overfit_tee/sync_h200.sh push > /dev/null
ssh -n -o BatchMode=yes higgs@172.30.1.212 'bash /home/higgs/garment-tee-bench/repo/scripts/overfit_tee/remote/phase1/run_gate1.sh'
scripts/overfit_tee/sync_h200.sh pull outputs/overfit_tee/gate1
