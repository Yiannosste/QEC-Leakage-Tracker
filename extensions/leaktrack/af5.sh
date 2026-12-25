#!/bin/bash
# fine level on all shots at d=5, validation: af5.sh basis patch ..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 CHIP=wil; b=$1; shift
for p in "$@"; do PATCH=d5_at_$p python allfine.py wil $b 10,30,50 innov/v4w5_${p}_${b}_1.pkl; done
