# d=5, Google 72Q: decode the test shots of sample_11, then finish and decode sample_07. usage: q5.sh k
k=$1; P=python; export OMP_NUM_THREADS=1
n=(X_leak X_blind Z_leak Z_blind); n=${n[$k]}
until [ -e gfit/sample_11_d5_at_q5_5_${n}_ev.pkl ]; do sleep 5; done; sleep 2
$P gev.py d5 test $k 4 ev > gt5_$k.log 2>&1
until [ -e gfit/sample_07_d5_at_q5_5_${n}_free.pkl ]; do sleep 5; done; sleep 2
while pgrep -f "gev.py d5 ev $k 4" > /dev/null; do sleep 5; done
$P gev.py d5 ev $k 4 >> ge5_$k.log 2>&1
$P gev.py d5 test $k 4 ev >> gt5_$k.log 2>&1
