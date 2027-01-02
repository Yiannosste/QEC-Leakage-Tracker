#!/bin/bash
# all learning steps of one patch. berlin_run.sh patch threads "EM options" "search options" "label options"
export OMP_NUM_THREADS=1; PY=${PY:-python3}; P=$1; t=$2; f=berlin/${P#memory_}
[ -f ${f}_v1.pkl ] || $PY berlin_dev.py $P leak thr=$t $3 out=${f}_v1.pkl > ${f}_v1.log 2>&1
[ -f ${f}_s.pkl ] || $PY berlin_find.py $P ${f}_v1.pkl ${f}_s.pkl thr=$t $4 > ${f}_s.log 2>&1
[ -f ${f}_v3.pkl ] || $PY berlin_dev.py $P leak thr=$t init=${f}_s.pkl $3 out=${f}_v3.pkl > ${f}_v3.log 2>&1
[ -f ${f}_lab.pkl ] || $PY berlin_lab.py $P ${f}_v3.pkl ${f}_lab.pkl thr=$t $5 > ${f}_lab.log 2>&1
