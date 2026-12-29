#!/usr/bin/env bash
# all.sh rwt|measure|warp|final|export|glbcheck|bench|sheets [extra args]   one step for all six garments; CPU steps in parallel, GPU steps one by one under the lock
S=$1; shift; G="${GARMENTS:-c_blazer c_skirt c_shirt b_blazer b_skirt b_shirt}"; H=scripts/garment/remote/phase25; P=../../envs/phase25/bin/python; fail=0
export OMP_NUM_THREADS=5
case $S in
 rwt) for g in $G; do $P $H/rwt_springbone.py --garment $g "$@" > tmp/rwt_$g.log 2>&1 & done; wait; tail -qn 1 tmp/rwt_?_*.log | cut -c1-${CUT:-900};;
 measure) for g in $G; do render-python $H/measure_dynamic.py --garment $g "$@" > tmp/m_$g.log 2>&1 & done; wait; tail -qn 2 tmp/m_?_*.log;;
 export) for g in $G; do $P $H/export_warp_web.py --garment $g & done; wait;;
 bench) PATH=/home/higgs/garment-bench/envs/phase25-node/bin:$PATH node $H/bench_r3f.mjs vendor/three/node_modules/three $G > outputs/phase25/work/bench_r3f.json;;
 sheets) for g in $G; do render-python $H/dynamic_sheet.py build --garment $g 2>&1 | grep -E "sheet|Error" & done; wait;;
 glbcheck) for g in $G; do render-python $H/validate_glbs.py --garment $g 2>&1 | grep -E "^$g|Error|error" & done; wait;;
 final) M=scripts/garment/remote/vram_monitor_h200.py  # both methods, one at a time under the lock, with VRAM and time telemetry
  for g in $G; do for m in warp:warp_xpbd_cloth rwt:rwt_springbone; do n=${m%%:*}; x=""; [ $n = warp ] && x=--fresh-kernels
   OMP_NUM_THREADS=16 scripts/garment/gpu_lock_h200.sh $P $M --out-json outputs/phase25/work/$g/vram_$n.json --label ${g}_$n -- $P $H/${m#*:}.py --garment $g $x > tmp/f_${n}_$g.log 2>&1 || { fail=1; tail -n 5 tmp/f_${n}_$g.log; }
   echo "$g $n $(tail -n 1 tmp/f_${n}_$g.log | cut -c1-300)"; done; done; exit $fail;;
 warp) for g in $G; do scripts/garment/gpu_lock_h200.sh $P $H/warp_xpbd_cloth.py --garment $g "$@" > tmp/w_$g.log 2>&1 || fail=1; tail -n 1 tmp/w_$g.log | cut -c1-1500; done; exit $fail;;
esac
