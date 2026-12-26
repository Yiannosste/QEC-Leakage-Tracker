"""Writes FROZEN_wil3.json, the settings of the one-time Willow d=3 test of the version with found errors.   mk_freeze3.py validation.json"""
import json,hashlib,shutil,os,sys
V=json.load(open(sys.argv[1])); PS=['d3_at_'+q for q in ('q10_7','q2_7','q4_5','q4_9','q6_11','q6_3','q6_7','q8_5','q8_9')]; os.makedirs('wfit3',exist_ok=True); sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]; F={}
for p in PS:
    for b in 'XZ': F[p,b]=f'wfit3/wil_{p}_{b}.pkl'; shutil.copy(f'innov/v4w3_{p[6:]}_{b}_1.pkl',F[p,b])
for p in PS:
    for b in 'XZ': F[p,b,'lab']=f'wfit3/wil_{p}_{b}_labels.pkl'; shutil.copy(f'innov/l3f_{p[6:]}_{b}.pkl',F[p,b,'lab'])
J={"note":"Willow d=3, all nine patches, the version with the error groups that the decoder found itself. Written and committed before any test shot was decoded",
"honest":["no version of my decoder has decoded or learned from any shot from 25000 on at d=3",
 "I have seen the failure counts of Google's own decoders on all of these runs, because I checked the fit protocol on them (protocol.py)",
 "learning used shots 0..19999, detection events only, no labels. One search pass, as at d=5 and d=7, looked at on validation shots 20000..24999",
 "an earlier look at patch q6_7 on validation shots had shown only 3 % fewer failures than Libra without labels, so without labels I expect to stay behind AlphaQubit",
 "the settings of the stage with labels were chosen on patch q6_7 only, on its validation shots. The other eight patches got them unchanged"],
"two models per patch":"without labels (main result against Libra) and with labels of the learning shots 0..19999 (main result against AlphaQubit, which also learns from labels). Both are scored once and both are reported",
"learning with labels":"lab3.py: starts from the model without labels, twins with share .05 (found pairs .3), 160 steps, 200 shots per step and run, lr .05, weight of the syndrome evidence .02, runs with 10, 30 and 50 rounds",

"learning":"wilpipe.py free (leak tracking, 10 and 30 round runs), then w3pass.sh: pairs counted in error histories drawn from the decoder's own sum (runs with 30 and 50 rounds, X and Z pooled), all rates learned again with EM on the 10 and 30 round runs",
"validation, 5000 shots per run, 10, 30, 50 rounds, X and Z":V,
"engine":"lt11.cpp","levels":[[1e-3,1000,3.0],[1e-4,1000,0.0]],"floor":1e-3,"online_settings":{"cut":1e-4,"K":1000,"la":1,"lag":1},
"score":"wlong.py: weighted straight line through ln(1-2p) over 10 to 250 rounds, per patch and basis, then the mean, as Google does. Main comparisons: Libra on the same shots, AlphaQubit as published (6.50 +- 0.06 per 1000 rounds)",
"runs":{p[3:].replace('at_',''):{"chip":"wil","patch":p,"sample":"wil","models":{b:F[p,b] for b in 'XZ'},"shots":{str(r):([25000,35000] if r<=110 else [25000,30000]) for r in (10,30,50,70,90,110,130,150,170,190,210,230,250)},"online":False,"out":"w3test"} for p in PS}}
for p in PS: n=p[3:].replace('at_',''); J["runs"][n+'_labels']=dict(J["runs"][n],models={b:F[p,b,'lab'] for b in 'XZ'},out="w3test_labels")
for v in J["runs"].values(): v["models_sha256"]={b:sha(f) for b,f in v["models"].items()}
json.dump(J,open('FROZEN_wil3.json','w'),indent=1); print(list(J["runs"]))
