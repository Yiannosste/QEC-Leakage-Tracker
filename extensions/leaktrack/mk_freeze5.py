"""Writes FROZEN_wil5.json, the settings of the one-time Willow d=5 test of the version with found errors.   mk_freeze5.py validation.json"""
import json,hashlib,shutil,os,sys
V=json.load(open(sys.argv[1])); PS=['d5_at_q4_7','d5_at_q6_5','d5_at_q6_9','d5_at_q8_7']; os.makedirs('wfit5',exist_ok=True); sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]; F={}
for p in PS:
    for b in 'XZ': F[p,b]=f'wfit5/wil_{p}_{b}.pkl'; shutil.copy(f'innov/v4w5_{p[6:]}_{b}_1.pkl',F[p,b])
J={"note":"Willow d=5, the version with the error groups that the decoder found itself. Written and committed before any test shot was decoded with it",
"honest":["10 to 110 rounds: shots 25000..34999. The first version of my decoder was already scored on them (FROZEN_wil.json), so they are not fresh. They allow a paired comparison between the two versions",
 "130 to 250 rounds: shots 35000..39999. No version of my decoder has decoded or learned from any shot from 35000 on in these runs",
 "I have seen the failure counts of Google's own decoders on all of these runs, because I checked the fit protocol on them (protocol.py)",
 "the first version was planned on the long runs too (FROZEN_wil2.json, shots 25000..34999). I stopped it after 9 of 56 files, before I looked at any failure, because this version replaces it",
 "learning used shots 0..19999, detection events only, no labels. One search pass, as on the 72-qubit chip, checked on validation shots 20000..24999"],
"learning":"wilpipe.py (leak tracking, 10 and 30 round runs, FROZEN_wil.json), then w5pass.sh: pairs counted in error histories drawn from the decoder's own sum (runs with 30 and 50 rounds, X and Z pooled), all rates learned again with EM on the 10 and 30 round runs",
"validation, 5000 shots per run, 10, 30, 50 rounds, X and Z, 4 patches":V,
"engine":"lt11.cpp","levels":[[1e-3,1000,3.0],[1e-4,1000,0.0]],"floor":1e-3,"online_settings":{"cut":1e-4,"K":1000,"la":1,"lag":1},
"score":"wlong.py: weighted straight line through ln(1-2p) over 10 to 250 rounds, per patch and basis, then the mean, as Google does. Main comparisons: Libra on the same shots, AlphaQubit as published (3.03 +- 0.03 per 1000 rounds)",
"runs":{p[3:].replace('at_',''):{"chip":"wil","patch":p,"sample":"wil","models":{b:F[p,b] for b in 'XZ'},"shots":{str(r):([25000,35000] if r<=110 else [35000,40000]) for r in (10,30,50,70,90,110,130,150,170,190,210,230,250)},"online":False,"out":"w5test"} for p in PS}}
for v in J["runs"].values(): v["models_sha256"]={b:sha(f) for b,f in v["models"].items()}
json.dump(J,open('FROZEN_wil5.json','w'),indent=1); print(list(J["runs"]),json.dumps(J["runs"])[:500])
