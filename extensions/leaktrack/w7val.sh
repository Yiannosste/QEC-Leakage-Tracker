#!/bin/bash
# after the second search at d=7: fine level on all validation shots, first and second search next to each other.  w7val.sh basis
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil PATCH=d7_at_q6_7; b=$1; PY=python
while [ ! -e innov/v4w7_${b}_2.done ]; do sleep 2; done
$PY wvalg.py $b 10,30,50 innov/v4w7_${b}_1.pkl innov/v4w7_${b}_2.pkl; $PY allfine.py wil $b 10,30,50 innov/v4w7_${b}_2.pkl; echo "w7val: $b done"
