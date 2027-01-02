#!/bin/bash
# the one-time Willow d=5 test: takes the next file that nobody has started, patch after patch.  w5next.sh patch ..
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
for p in "$@"; do python xtest.py FROZEN_wil5.json $p next; done; echo "w5next done: $*"
