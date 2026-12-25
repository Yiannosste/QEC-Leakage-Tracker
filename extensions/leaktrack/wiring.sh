# which far-apart checks fire together, in all data sets, and the figure of it
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; mkdir -p far
CHIP=wil python fardir.py wil d7_at_q6_7 10,13,30,50,70,90,110,130,150,170,190,210,230,250 25000 far/wil_d7_at_q6_7.json
for p in d5_at_q4_7 d5_at_q6_5 d5_at_q6_9 d5_at_q8_7; do CHIP=wil python fardir.py wil $p 10,30,50,70,90,110,130 25000 far/wil_$p.json 1.5; done
for s in sample_07 sample_11; do python fardir.py $s d5_at_q5_5 10,15,20,25,30,35,40,45,50 25000 far/$s.json; done
CHIP=syc python fardir.py even d5_at_q5_5 13,15,17,19,21,23,25 50000 far/syc.json
python fig_wiring.py far/wil_d7_at_q6_7.json wiring.png wiring.json "Willow, d = 7=far/wil_d7_at_q6_7.json" "Willow, d = 5 (4, 7)=far/wil_d5_at_q4_7.json" "Willow, d = 5 (6, 5)=far/wil_d5_at_q6_5.json" "Willow, d = 5 (6, 9)=far/wil_d5_at_q6_9.json" "Willow, d = 5 (8, 7)=far/wil_d5_at_q8_7.json" "72Q, with removal=far/sample_07.json" "72Q, without removal=far/sample_11.json" "Sycamore (2022)=far/syc.json"
