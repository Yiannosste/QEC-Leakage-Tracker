#!/bin/bash
# the one-time Willow d=5 test, patch after patch.  w5test.sh part parts patch ..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; k=$1; n=$2; shift 2
for p in "$@"; do python xtest.py FROZEN_wil5.json $p $k $n; done; echo "w5test part $k done: $*"
