#!/usr/bin/env bash
# Local: push, run Gate 1 and its tests on the H200 (about one minute), pull the results. Usage: scripts/multi_layer/phase1/run_gate1.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
scripts/multi_layer/sync_h200.sh push > /dev/null
ssh -n -o BatchMode=yes higgs@172.30.1.212 'set -e; set -a; . /home/higgs/multi-layer-bench/.env; set +a; cd /home/higgs/multi-layer-bench/repo
bash scripts/multi_layer/remote/phase1/run_gate1.sh
../envs/prep/bin/python tests/multi_layer/test_phase1_ml.py --out-json outputs/multi_layer/gate1/hygiene_tests.json | cut -c1-200'
scripts/multi_layer/sync_h200.sh pull outputs/multi_layer/gate1
