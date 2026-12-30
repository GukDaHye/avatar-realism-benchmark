#!/usr/bin/env bash
# Install the draco-glb command under /home/higgs/multi-layer-bench/tools. Idempotent. Run on the H200 with the .env loaded.
set -euo pipefail
GB=/home/higgs/multi-layer-bench
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first: HOME is outside $GB" >&2; exit 3; }
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$GB/tools/draco"
mkdir -p "$W"; cp "$SRC"/{package.json,draco_glb.mjs} "$W/"; [[ ! -f "$SRC/package-lock.json" ]] || cp "$SRC/package-lock.json" "$W/"
cd "$W"
if [[ -f package-lock.json ]]; then npm ci --ignore-scripts --no-audit --no-fund; else npm install --ignore-scripts --no-audit --no-fund; fi
cp package-lock.json "$SRC/"
printf '#!/usr/bin/env bash\nexec %s/tools/build/bin/node %s/draco_glb.mjs "$@"\n' "$GB" "$W" > "$GB/tools/bin/draco-glb"
chmod 755 "$GB/tools/bin/draco-glb"
