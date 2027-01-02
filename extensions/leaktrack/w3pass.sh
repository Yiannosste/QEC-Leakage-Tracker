#!/bin/bash
# Willow d=3: the same as w5pass.sh (one search for missing error pairs, no labels), then validation next to Google's decoders. w3pass.sh patch..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil RL=10,30; PY=python
for p in $@; do export PATCH=d3_at_$p; t=w3${p/_/}
  while [ ! -f wfit/wil_d3_at_${p}_X_leak_free.pkl ] || [ ! -f wfit/wil_d3_at_${p}_Z_leak_free.pkl ]; do sleep 10; done; sleep 1
  for b in X Z; do [ -f innov/w0_d3${p}_$b.pkl ] || $PY wstart.py $b innov/w0_d3${p}_$b.pkl > innov/w0_d3${p}_$b.log 2>&1 & done; wait
  ./passes2.sh wil $t innov/w0_d3${p}_X.pkl innov/w0_d3${p}_Z.pkl innov/v4w3_$p "30 50" 15000 4000 1 > passes_$t.log 2>&1
  for b in X Z; do $PY wvalg.py $b 10,30,50 innov/w0_d3${p}_$b.pkl innov/v4w3_${p}_${b}_1.pkl > innov/val_w3${p/_/}_$b.log 2>&1 & done; wait; for b in X Z; do echo "w3pass: $p $b $(tail -1 innov/val_w3${p/_/}_$b.log | cut -c1-330)"; done
done
