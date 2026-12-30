#!/usr/bin/env bash
# Whole Gate 3 from this machine: push code, settle and export on the H200, /verify both cases, comparison sheet, fetch states.
#   run_gate3.sh [export]     "export" keeps the settled states and repeats everything after them
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
H=higgs@172.30.1.212; G=/home/higgs/multi-layer-bench/outputs/gate3; O=outputs/multi_layer/gate3
bash scripts/multi_layer/sync_h200.sh push >/dev/null
ssh -o BatchMode=yes -o ServerAliveInterval=30 $H "bash /home/higgs/multi-layer-bench/repo/scripts/multi_layer/remote/phase25/run_gate3.sh ${1:-}"
mkdir -p $O/states
rsync -a -e "ssh -o BatchMode=yes" $H:$G/states/ $O/states/
rsync -a -e "ssh -o BatchMode=yes" "$H:$G/gate3_run.json" $O/
bash scripts/multi_layer/phase25/verify_case3.sh 3a $G/gate3_3layer_untucked $O/gate3_3layer_untucked > $O/verify_3a.log 2>&1 || { tail -20 $O/verify_3a.log; exit 1; }
bash scripts/multi_layer/phase25/verify_case3.sh 3b $G/gate3_3layer_tucked_in $O/gate3_3layer_tucked_in > $O/verify_3b.log 2>&1 || { tail -20 $O/verify_3b.log; exit 1; }
bash scripts/multi_layer/phase25/sheet.sh
