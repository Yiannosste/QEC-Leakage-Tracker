"""Writes FROZEN_wil7.json, the settings of the one-time Willow d=7 test.   mk_freeze7.py passes(1|2) validation.json fine|two
fine = every shot at cut 1e-4 (chosen on validation shots with allfine.py), two = the older two-level search"""
import json,hashlib,shutil,os,sys
k=int(sys.argv[1]); V=json.load(open(sys.argv[2])); LV={"fine":[[1e-4,1000,0.0]],"two":[[1e-3,1000,3.0],[1e-4,1000,0.0]]}[sys.argv[3]]; P='d7_at_q6_7'; os.makedirs('wfit7',exist_ok=True); sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]; F={}
for b in 'XZ': F[b]=f'wfit7/wil_{P}_{b}.pkl'; shutil.copy(f'innov/v4w7_{b}_{k}.pkl',F[b])
J={"note":"Willow d=7, the version with the error groups that the decoder found itself. Written and committed before any test shot of the d=7 runs was decoded",
"honest":["no version of my decoder has decoded or learned from d=7 shots from 25000 on",
 "I have seen the failure counts of Google's own decoders on all d=7 shots, because I checked the fit protocol on them (protocol.py: it reproduces the published Libra number)",
 "learning used shots 0..19999, detection events only, no labels. The number of search passes and the beam (one level, cut 1e-4, for every shot) were chosen on validation shots 20000..24999",
 "the online version was never tried at d=7 before this file. Its settings come from the 72-qubit chip",
 "the long runs have fewer test shots only to save computing time"],
"learning":"wilpipe.py stage 1 (leak tracking, 10 and 30 round runs), then passes2.sh: pairs counted in error histories drawn from the decoder's own sum (X and Z runs pooled), all rates learned again with EM on the 10 and 30 round runs",
"passes":k,"validation, 5000 shots per run, 10, 30, 50 rounds, X and Z":V,
"engine":"lt11.cpp","levels":LV,"floor":1e-3,"online_settings":{"cut":1e-4,"K":1000,"la":1,"lag":1},
"score":"wlong.py: weighted straight line through ln(1-2p) over 10 to 250 rounds, X and Z, then the mean, as Google does. Main comparisons: Libra on the same shots, AlphaQubit as published (1.43 +- 0.03 per 1000 rounds)",
"runs":{"d7":{"chip":"wil","patch":P,"sample":"wil","models":F,"shots":{str(r):([25000,35000] if r<=110 else [25000,30000]) for r in (10,30,50,70,90,110,130,150,170,190,210,230,250)},"online":False,"out":"w7test"}}}
J["runs"]["d7_online"]=dict(J["runs"]["d7"],online=True,kinds=["online"])
for v in J["runs"].values(): v["models_sha256"]={b:sha(f) for b,f in v["models"].items()}
json.dump(J,open('FROZEN_wil7.json','w'),indent=1); print(json.dumps(J["runs"])[:700])
