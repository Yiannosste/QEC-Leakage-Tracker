#!/bin/bash
# Sycamore d=5: leaks born in a CZ gate and absent qubits, the recipe of FROZEN_google3.json. No labels. syc_gates.sh syc_even|syc_odd basis
cd "$(dirname "$0")"; export SAMPLE=$1 PATCH=d5_at_q5_5; . ./syc_env.sh; PY=python; S=$1; b=$2; R=9,13,17,21,25; g=innov/gt_${S}_$b; out=innov/g0_${S}_d5_at_q5_5_$b.pkl; L=logs/gates_${S}_$b.log; mkdir -p innov logs gcache gfit
[ -f ${g}1.pkl ] || $PY syc4.py run vg.py $S $b ${g}1.pkl $R 12 400 40 400 1.8 1e-9 >> $L 2>&1
[ -f ${g}2.pkl ] || $PY trimg.py ${g}1.pkl ${g}2.pkl 5e-5 >> $L 2>&1
[ -f ${g}3.pkl ] || $PY syc4.py run absent.py $S $b ${g}2.pkl ${g}3.pkl $R 20 400 1.8 absent >> $L 2>&1
[ -f $out ] || $PY syc4.py run absent2.py $S $b ${g}3.pkl $out $R 24 400 1.8 >> $L 2>&1
