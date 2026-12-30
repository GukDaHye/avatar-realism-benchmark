#!/usr/bin/env bash
# Bundle the dynamic player on the H200 with the pinned packages of web_verify (tools/web-build). Output: web_dynamic/dist/.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$GB/worktrees/phase25/web-build"
mkdir -p "$W" "$SRC/dist"; [[ -e "$W/node_modules" ]] || ln -s "$GB/tools/web-build/node_modules" "$W/node_modules"
rm -rf "$W/src"; cp -r "$SRC/src" "$W/src"; cd "$W"
./node_modules/.bin/esbuild src/viewer_dynamic.jsx --bundle --minify --format=esm --target=es2022 --jsx=automatic --define:process.env.NODE_ENV='"production"' --legal-comments=linked --outfile="$SRC/dist/dynamic_bundle.js"
