#!/usr/bin/env bash
# On the H200: build the three imperfect test meshes and fit them in parallel (CPU).
set -euo pipefail
GB=/home/higgs/garment-bench
cd "$GB/repo"
set -a; . "$GB/.env"; set +a
export PATH="$GB/tools/bin:$PATH"
P=scripts/garment/remote/phase1 O=outputs/gate1_garment
render-python $P/build_dummy_garments.py --meta $O/garment_meta.json --out $O/dummies/raw > $O/dummies_build.log 2>&1
pids=()
for x in "outer wool_blazer" "skirt tweed_skirt" "top cotton_shirt"; do
  set -- $x
  render-python $P/fit_garment.py --raw-mesh $O/dummies/raw/dummy_$1.glb --slot $1 --fabric $2 --meta $O/garment_meta.json \
    --out-blend $O/dummies/dummy_$1.blend --out-glb $O/dummies/dummy_$1.glb > $O/dummies/dummy_$1.log 2>&1 &
  pids+=($!)
done
ok=0
for p in "${pids[@]}"; do wait "$p" || ok=1; done
[ $ok = 0 ] || { tail -n 5 $O/dummies/*.log; exit 1; }
rm -f $O/dummies_build.log $O/dummies/*.log
