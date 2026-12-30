#!/usr/bin/env bash
# Whole Gate 2 from this machine: push code, settle and export on the H200, /verify both cases, comparison sheet, fetch states.
#   run_gate2.sh [export]     "export" keeps the settled states and repeats everything after them
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
H=higgs@172.30.1.212; G=/home/higgs/multi-layer-bench/outputs/gate2; O=outputs/multi_layer/gate2
bash scripts/multi_layer/sync_h200.sh push >/dev/null
ssh -o BatchMode=yes -o ServerAliveInterval=30 $H "bash /home/higgs/multi-layer-bench/repo/scripts/multi_layer/remote/phase2/run_gate2.sh ${1:-}"
mkdir -p $O/states
rsync -a -e "ssh -o BatchMode=yes" $H:$G/states/ $O/states/
rsync -a -e "ssh -o BatchMode=yes" "$H:$G/gate2_run.json" $O/
bash scripts/multi_layer/phase2/verify_case.sh untucked $G/case2a_untucked $O/case2a_untucked > $O/verify_2a.log 2>&1 || { tail -20 $O/verify_2a.log; exit 1; }
bash scripts/multi_layer/phase2/verify_case.sh tucked_in $G/case2b_tucked_in $O/case2b_tucked_in > $O/verify_2b.log 2>&1 || { tail -20 $O/verify_2b.log; exit 1; }
bash scripts/multi_layer/phase2/sheet.sh
