#!/usr/bin/env bash
# Build, copy the page, open it in Chrome.   package.sh [share dir]     vendor/ is placed once by hand, see vendor/THIRD_PARTY.txt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
SHARE="${1:-/Users/dahye/orca/projects/avatar-realism-benchmark/deliverables/overfit_tee_web_share}"; F=outputs/overfit_tee/standalone
scripts/overfit_tee/packaging/build_remote.sh "$SHARE" "$F" > "/tmp/standalone_build.log" 2>&1 || { tail -20 /tmp/standalone_build.log; exit 1; }
cp scripts/overfit_tee/packaging/index.html "$SHARE/index.html"
python3 scripts/overfit_tee/packaging/capture_share.py --share "$SHARE" --facts "$F"
