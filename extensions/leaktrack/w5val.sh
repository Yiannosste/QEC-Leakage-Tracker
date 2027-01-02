#!/bin/bash
# validation of the Willow d=5 models with found errors, patch by patch, as soon as each one has been learned. w5val.sh basis patch..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil; PY=python; b=$1; shift
for p in $@; do while [ ! -f innov/v4w5_${p}_${b}_1.done ]; do sleep 10; done
  PATCH=d5_at_$p $PY wvalg.py $b 10,30,50 innov/w0_${p}_$b.pkl innov/v4w5_${p}_${b}_1.pkl > innov/val_w5${p/_/}_$b.log 2>&1; echo "w5val: $p $b $(tail -1 innov/val_w5${p/_/}_$b.log | cut -c1-300)"
done
