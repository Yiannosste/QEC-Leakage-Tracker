#!/bin/bash
# the decoder looks for its missing error classes and learns them. No labels. Works for every chip (CHIP=wil PATCH=.. in the environment for Willow).
# RL=10,30 in the environment: learn on other round counts than the counting
# passes2.sh sample tag start_X.pkl start_Z.pkl prefix "rounds" shots_to_count shots_per_em_step passes
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=python; S=$1; t=$2; p=$5; R=$6; RC=${RL:-$(echo $R | tr ' ' ',')}; n=$7; nb=$8; np=${9:-2}; declare -A F; F[X]=$3; F[Z]=$4
one() { b=$1; f=${F[$b]}
  for k in $(seq 1 $np); do g=${t}p$k; ./cooc2_run.sh $S $g $b $f real $n $R > cooc/${g}_$b.log 2>&1; while [ $(ls cooc/${g}_[XZ]_real_r*.npz 2>/dev/null | wc -l) -lt $((2*$(echo $R | wc -w))) ]; do sleep 5; done; sleep 2
    if [ $k -eq $np ]; then st=16; th=.985; tr=5e-6; else st=9; th=.97; tr=""; fi
    [ -f ${p}_${b}_$k.done ] || { $PY emx2.py $S $g $b $f ${p}_${b}_$k.pkl $RC 3 1.5 $th $st $nb 1.6 $tr > ${p}_${b}_$k.log 2>&1 && touch ${p}_${b}_$k.done; }; f=${p}_${b}_$k.pkl; done; }
one X & one Z & wait; echo done
