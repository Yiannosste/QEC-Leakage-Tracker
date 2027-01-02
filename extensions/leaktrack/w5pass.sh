#!/bin/bash
# Willow d=5: one pass of the search for missing error pairs, label-free, on every patch. Starts from the frozen fits. w5pass.sh patch..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil RL=10,30; PY=python
for p in $@; do export PATCH=d5_at_$p; t=w5${p/_/}
  for b in X Z; do [ -f innov/w0_${p}_$b.pkl ] || $PY wstart.py $b > innov/w0_${p}_$b.log 2>&1 & done; wait
  ./passes2.sh wil $t innov/w0_${p}_X.pkl innov/w0_${p}_Z.pkl innov/v4w5_$p "30 50" 12000 1500 1 > passes_$t.log 2>&1; echo "w5pass: $p done"
done
