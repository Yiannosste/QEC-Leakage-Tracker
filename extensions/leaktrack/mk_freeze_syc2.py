"""Writes FROZEN_syc2.json, the settings of the one-time Sycamore test of the final recipe, with and without labels, d=3 and d=5.   mk_freeze_syc2.py folder_with_models validation.json s0|g0 (the start used at d=5)"""
import json,hashlib,shutil,os,sys
I,V,st=sys.argv[1],json.load(open(sys.argv[2])),sys.argv[3]; PS=['d3_at_q3_5','d3_at_q5_3','d3_at_q5_7','d3_at_q7_5','d5_at_q5_5']; os.makedirs('sfit2',exist_ok=True); sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]
J={"note":"Sycamore d=3 and d=5, the final recipe (leak tracking, error groups that the decoder found itself), without labels and with labels. Written and committed before any test shot was decoded by these models",
"honest":["d=5: an older version of my decoder, without labels and without found errors, was already scored on these test shots. No setting was chosen from that result, but the shots are not fresh",
 "d=3: other decoders of mine were already scored on these test shots, this one never",
 "these are the only shots with published AlphaQubit numbers, so there is no fresh alternative",
 "every choice was made on validation shots 20000..24999 of the learning half. Each half is used to learn and validate for a test on the other half, so a validation shot of one fold is a test shot of the other fold, as in the split of Google and AlphaQubit"],
"two results per distance":"without labels (compared only with decoders without labels) and with labels (compared with AlphaQubit, which also learns from labels)",
"folds":"syc_even: learns on even shots, tested on odd shots. syc_odd: the other way round. Shots in reordered numbers: 0..19999 learn, 20000..24999 validation, 25000..49999 test",
"learning":"syc4.sh: first fit without labels (sycpipe.py), one search for missing error pairs, EM again (passes2.sh)","learning with labels":"mmi4.py: one penalized regression on all learning shots, penalty by cross-validation inside the learning shots. Two versions, without twins (lm) and with twins of share .01 and .02 (ln)",
"decision with labels":"the sum of three log odds (free, lm and ln), each cut at +-8. Positive means flip. The same rule at both distances. Chosen on validation: at d=3 the twins made 5 of 16 models worse, at d=5 two models without twins got worse, and the sum is safe against both","clip":8.,"start at d=5":st,"gate leaks (g0)":"tried at d=5 without labels on 80000 validation shots, 20887 failures against 20822, so not used","validation, 5000 shots per run, 13 round counts":V,
"engine":"lt11.cpp","levels":[[1e-3,1000,3.0],[1e-4,1000,0.0]],"floor":1e-3,
"score":"syc_score2.py: weighted straight line through ln(1-2p), rounds 3 to 25, mean over patches, bases and folds. Main comparison: with labels against AlphaQubit as published (2.901 % at d=3, 2.748 % at d=5). Also Google's tensor network decoder on the same shots","runs":{}}
for S in ('syc_even','syc_odd'):
    for p in PS:
        for k in ('free','lm','ln'):
            m={}
            for b in 'XZ':
                x=f'{st if p[1]=="5" else "s0"}_{S}_{p}_{b}'; f=f'{I}/f_{x}_1.pkl' if k=='free' else f'{I}/{k}_{x}.pkl'; m[b]=f'sfit2/{S}_{p}_{b}_{k}.pkl'; shutil.copyfile(f,m[b])
            J['runs'][f'{S}_{p}_{k}']=dict(chip='syc',patch=p,sample=S,models=m,models_sha256={b:sha(f) for b,f in m.items()},shots={str(r):[25000,50000] for r in range(1,26,2)},online=False,out='stest2/'+k)
json.dump(J,open('FROZEN_syc2.json','w'),indent=1); print(len(J['runs']),'runs')
