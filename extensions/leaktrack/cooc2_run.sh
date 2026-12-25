#!/bin/bash
# cooc2_run.sh sample tag basis model.pkl real|model shots rounds...
export OMP_NUM_THREADS=1; S=$1; t=$2; b=$3; f=$4; w=$5; n=$6; shift 6
for r in $@; do [ -f cooc/${t}_${b}_${w}_r$r.npz ] || python cooc2.py $S $b $f $r $w 0 $n 4 cooc/${t}_${b}_${w}_r$r.npz; done
