#!/bin/bash
# Sycamore, one patch and one learning half: start, search for missing pairs (no labels), last stage with labels (mmi4.py), validation. Resumes. X and Z side by side.
# PAR=1: all label runs at the same time, PROCS: processes of each, MMI: more options for mmi4.py
# syc4.sh syc_even|syc_odd patch shots_to_count shots_per_em_step "name=twin,twinx ..." [start prefix, default: the first fit]
cd "$(dirname "$0")"; export SAMPLE=$1 PATCH=$2 RL=1,3,5,7,9,11,13,15,17,19,21,23,25; . ./syc_env.sh; PY=python; S=$1; p=$2; n=$3; nb=$4; labs=$5; k=${S}_$p; st=${6:-innov/s0}; t=$(basename $st)_$k; mkdir -p innov cooc logs
if [ $st = innov/s0 ]; then for b in X Z; do [ -f innov/s0_${k}_$b.pkl ] || $PY syc4.py start $b innov/s0_${k}_$b.pkl > logs/start_${k}_$b.log 2>&1 & done; wait; fi
[ -f innov/f_${t}_Z_1.done ] && [ -f innov/f_${t}_X_1.done ] || ./passes2.sh $S $t ${st}_${k}_X.pkl ${st}_${k}_Z.pkl innov/f_$t "17 25" $n $nb 1 > logs/pass_$t.log 2>&1
one() { b=$1; f=innov/f_${t}_${b}_1.pkl; all=${st}_${k}_$b.pkl\ $f
  for l in $labs; do nm=${l%%=*}; o=$(echo ${l#*=} | tr , ' '); g=innov/l${nm}_${t}_$b.pkl; [ -f $g ] || { $PY mmi4.py $b $f $g procs=${PROCS:-1} lcut=3 keep=0.2 twin=${o% *} twinx=${o#* } "lams=[0.003,0.01,0.03]" $MMI > logs/l${nm}_${t}_$b.log 2>&1 & [ -n "$PAR" ] || wait; }; all="$all $g"; done; wait
  [ -n "$PAR" ] && { for m in $all; do $PY syc4.py val $b $m > /dev/null 2>&1 & done; wait; }
  $PY syc4.py val $b $all > logs/val_${t}_$b.log 2>&1; cat logs/val_${t}_$b.log | grep VAL; }
one X & one Z & wait
