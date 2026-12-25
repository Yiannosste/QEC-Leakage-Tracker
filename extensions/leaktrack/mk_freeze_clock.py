"""Writes FROZEN_clock.json: the test of the clock on the 72-qubit chip. mk_freeze_clock.py validation.json"""
import json,sys,hashlib,shutil,os
V=json.load(open(sys.argv[1])); os.makedirs('gfitc',exist_ok=True); M={}
for k,src in (('d3_clock','clk/d357_clock_{b}.pkl'),('d3_same','clk/d357_flat_{b}.pkl'),('d5_clock','clk/v5end_07_{b}.pkl'),('d5_final','gfit4/sample_07_d5_at_q5_5_{b}.pkl')):
    M[k]={}
    for b in 'XZ':
        f=src.format(b=b)
        if k!='d5_final': g=f'gfitc/{k}_{b}.pkl'; shutil.copy(f,g); f=g
        M[k][b]=f
sh=lambda f: hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]; R=[str(r) for r in range(5,51,5)]
J=dict(note='does the decoder make fewer failures when it knows that some error rates follow a clock? Written and committed before these shots were decoded with these models',
 honest=['d3: the d = 3 code at q5_7 of sample_07. No version of my decoder has decoded shots from 25000 on of this code','d5: shots 25000..49999 of sample_07 at d = 5 were scored with earlier versions (FROZEN_google.json, FROZEN_google2.json, FROZEN_google3.json), not with these two models',
  'the code at q5_7 was chosen because it holds both strong swaps, seen in shots 0..24999','the clock was found by looking at shots 0..24999 without labels'],
 new='one more setting per error class: the rate follows 1 + depth*cos(2 pi round/period + phase) when the data ask for it (clkem.py). Everything else is the final version',
 learning='clkem.py, 10 steps of 3000 shots per run length, runs with 10, 20, 30, 40, 50 rounds, shots 0..19999, no labels. The control d3_same is the same learning without a clock',
 validation=V,engine='lt11.cpp',levels=[[1e-3,1000,3.0],[1e-4,1000,0.0]],floor=1e-3,online_settings=dict(cut=1e-4,K=1000,la=1,lag=1),
 main_comparison='failures over all run lengths and both bases: d3_clock against d3_same, d5_clock against d5_final, exact McNemar',runs={})
for k in M: J['runs'][k]=dict(chip='72',patch='d3_at_q5_7' if k[:2]=='d3' else 'd5_at_q5_5',sample='sample_07',models=M[k],shots={r:[25000,50000] for r in R},online=False,out=f'clktest/{k}',models_sha256={b:sh(f) for b,f in M[k].items()})
json.dump(J,open('FROZEN_clock.json','w'),indent=1); print({k:v['models_sha256'] for k,v in J['runs'].items()})
