#!/usr/bin/env bash
# H200: bundle the preview page with the pinned packages of tools/web-build and collect licences. Load .env first. Output: $GB/outputs/packaging/vendor/
set -euo pipefail
GB=/home/higgs/multi-layer-bench
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first: HOME is outside $GB" >&2; exit 3; }
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$GB/tmp/share_build"; V="$GB/outputs/packaging/vendor"; N="$GB/tools/web-build/node_modules"
rm -rf "$W" "$V"; mkdir -p "$W" "$V/draco" "$V/licenses"; trap 'rm -rf "$W"' EXIT
ln -s "$N" "$W/node_modules"; cp -r "$H/src" "$W/src"; cp "$H/../../web_dynamic/src/cloth.js" "$W/src/"; cd "$W"
"$N/.bin/esbuild" src/share.jsx --bundle --minify --format=esm --target=es2022 --jsx=automatic --define:process.env.NODE_ENV='"production"' --legal-comments=eof --metafile=meta.json --outfile="$V/share_viewer.js"
cp "$N/three/examples/jsm/libs/draco/gltf/"draco_{decoder.js,decoder.wasm,wasm_wrapper.js} "$V/draco/"
python3 - "$N" "$V" <<'P'
import glob, json, os, re, shutil, sys
N, V = sys.argv[1:]
used = sorted({m[1] for f in json.load(open("meta.json"))["inputs"] if (m := re.search(r".*node_modules/((?:@[^/]+/)?[^/]+)/", f))})
rows = ["Everything in this folder is used unmodified; share_viewer.js bundles these npm packages with our own page code:", ""]
for p in used:
    j = json.load(open(f"{N}/{p}/package.json"))
    lic = [f for f in glob.glob(f"{N}/{p}/*") if re.match(r"licen[sc]e", os.path.basename(f), re.I)]
    name = "LICENSE." + p.strip("@").replace("/", "-") + ".txt"
    if lic:
        shutil.copyfile(lic[0], f"{V}/licenses/{name}")
    else:                                              # @react-three/fiber: MIT in package.json, but the npm package has no licence file
        assert j["license"] == "MIT", p
        body = open(f"{N}/zustand/LICENSE").read().split("\n\n", 2)[2]
        open(f"{V}/licenses/{name}", "w").write(f"MIT License (standard text; the npm package declares MIT in package.json and has no licence file)\n\nCopyright (c) {j['author']} and contributors\n\n{body}")
    rows.append(f"{p:32}{j['version']:10}{str(j.get('license')):14}licenses/{name}")
three = json.load(open(f"{N}/three/package.json"))["version"]
rows += ["", f"draco/draco_*                   Google Draco glTF decoder as shipped in three {three} (npm), Apache-2.0     draco/LICENSE.draco.txt",
         "../body.glb                     GNM mannequin (Google GNM Head and Body), Apache-2.0     draco/LICENSE.draco.txt holds the same licence text"]
open(f"{V}/THIRD_PARTY.txt", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
P
