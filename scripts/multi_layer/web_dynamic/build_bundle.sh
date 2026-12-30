#!/usr/bin/env bash
# Bundle the dynamic player on the H200 with the pinned packages of web_verify (tools/web-build). Run there with .env loaded. Output: web_dynamic/dist/.
set -euo pipefail
GB=/home/higgs/multi-layer-bench
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first: HOME is outside $GB" >&2; exit 3; }
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$GB/tmp/web_dynamic_build"
rm -rf "$W"; mkdir -p "$W" "$SRC/dist"; ln -s "$GB/tools/web-build/node_modules" "$W/node_modules"; cp -r "$SRC/src" "$W/src"; cd "$W"
./node_modules/.bin/esbuild src/viewer_dynamic.jsx --bundle --minify --format=esm --target=es2022 --jsx=automatic --define:process.env.NODE_ENV='"production"' --legal-comments=linked --outfile="$SRC/dist/dynamic_bundle.js"
rm -rf "$W"
