#!/usr/bin/env bash
# Bundle the R3F viewer on the H200 (the Mac has no Node). Run there with the .env loaded; output: web_verify/dist/.
# Package install scripts are disabled. package-lock.json pins every dependency.
set -euo pipefail
GB=/home/higgs/multi-layer-bench
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first: HOME is outside $GB" >&2; exit 3; }
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$GB/tools/web-build"
mkdir -p "$W" "$SRC/dist/draco"
cp "$SRC/package.json" "$W/"; [[ ! -f "$SRC/package-lock.json" ]] || cp "$SRC/package-lock.json" "$W/"
rm -rf "$W/src"; cp -r "$SRC/src" "$W/src"
cd "$W"
if [[ -f package-lock.json ]]; then npm ci --ignore-scripts --no-audit --no-fund; else npm install --ignore-scripts --no-audit --no-fund; fi
cp package-lock.json "$SRC/"
./node_modules/.bin/esbuild src/viewer.jsx --bundle --minify --format=esm --target=es2022 --jsx=automatic \
  --define:process.env.NODE_ENV='"production"' --legal-comments=linked --outfile="$SRC/dist/viewer_bundle.js"
cp node_modules/three/examples/jsm/libs/draco/gltf/draco_{decoder.wasm,wasm_wrapper.js} "$SRC/dist/draco/"
ls -la "$SRC/dist" "$SRC/dist/draco"
