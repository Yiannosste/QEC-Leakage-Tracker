#!/bin/bash
# the decoder looks for its missing error classes and learns them, again and again. No labels.
# passes.sh sample tag final_X.pkl final_Z.pkl prefix     (counts of pass 1 must be there or are made here)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=python; S=$1; t=$2; fX=$3; fZ=$4; p=$5; R="10 15 20 25 30"; RC=10,15,20,25,30
wait_files() { while [ $(ls cooc/$1_[XZ]_real_r*.npz 2>/dev/null | wc -l) -lt 10 ]; do sleep 3; done; sleep 2; }
./cooc2_run.sh $S $t X $fX real 20000 $R > cooc/${t}_X.log 2>&1 & ./cooc2_run.sh $S $t Z $fZ real 20000 $R > cooc/${t}_Z.log 2>&1 & wait; wait_files $t
$PY emx2.py $S $t X $fX ${p}_X_1.pkl $RC 3 1.5 .97 9 1500 1.6 > ${p}_X_1.log 2>&1 & $PY emx2.py $S $t Z $fZ ${p}_Z_1.pkl $RC 3 1.5 .97 9 1500 1.6 > ${p}_Z_1.log 2>&1 & wait
./cooc2_run.sh $S ${t}2 X ${p}_X_1.pkl real 20000 $R > cooc/${t}2_X.log 2>&1 & ./cooc2_run.sh $S ${t}2 Z ${p}_Z_1.pkl real 20000 $R > cooc/${t}2_Z.log 2>&1 & wait; wait_files ${t}2
$PY emx2.py $S ${t}2 X ${p}_X_1.pkl ${p}_X_2.pkl $RC 3 1.5 .985 16 1500 1.6 5e-6 > ${p}_X_2.log 2>&1 & $PY emx2.py $S ${t}2 Z ${p}_Z_1.pkl ${p}_Z_2.pkl $RC 3 1.5 .985 16 1500 1.6 5e-6 > ${p}_Z_2.log 2>&1 & wait
echo done
