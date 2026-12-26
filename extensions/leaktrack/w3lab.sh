#!/bin/bash
# Willow d=3, last stage with labels (shots 0..19999), after w3pass.sh. Settings chosen on patch q6_7 only. Then validation. w3lab.sh basis patch..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil; PY=python; b=$1; shift
for p in $@; do export PATCH=d3_at_$p; s=innov/v4w3_${p}_${b}_1
  while [ ! -f $s.done ]; do sleep 10; done
  [ -f innov/l3f_${p}_$b.pkl ] || $PY lab3.py $b $s.pkl innov/l3f_${p}_$b.pkl 10,30,50 160 200 .05 .02 .05 .3 > innov/l3f_${p}_$b.log 2>&1
  $PY wvalg.py $b 10,30,50 $s.pkl innov/l3f_${p}_$b.pkl > innov/val_l3f_${p}_$b.log 2>&1; echo "w3lab: $p $b $(tail -1 innov/val_l3f_${p}_$b.log | cut -c1-330)"
done
