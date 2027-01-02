import json,hashlib
P='d5_at_q5_5'; sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]; mod=lambda S:{b:f'gfit4/{S}_{P}_{b}.pkl' for b in 'XZ'}
J={"note":"the version with the error groups that the decoder found itself (one pass). Written and committed before any test shot was decoded with it",
"honest":["fresh: the 7 and 19 round files of sample_07. No version of my decoder has decoded them or learned from them, and I have not looked at Google's failures there",
 "used: sample_11 has no fresh shots left. Shots 35000..49999 were scored once with the first version (FROZEN_google2.json) and lie inside the third scoring (FROZEN_google3.json)",
 "all choices were made on validation shots 20000..24999. One pass and two passes gave the same failures there (4777 and 4786 on sample_07), so I took one"],
"new":"on top of FROZEN_google3.json: whole error histories are drawn from the decoder's own sum (4 per shot, no labels), every two faults that come together more often than independent faults would (z > 3, up to 3.7 sites and one round apart) become a new error class, and all rates are learned again",
"learning":"counting: shots 0..19999 of the runs with 10, 15, 20, 25, 30 rounds, X and Z runs pooled (cooc2.py). Learning: emx2.py, 9 steps, 1500 random shots per run and step, over-relaxed (1.6), start = pair rates x 1.5, single faults x 0.97. Script: passes.sh, first pass",
"validation":{"sample_07, rounds 10,20,30,40,50":{"without groups":4924,"one pass":4777,"two passes":4786},"sample_11, rounds 10,20,25,30,40,50":{"without groups":7159,"one pass":7017}},
"engine":"lt10.cpp","levels":[[1e-3,1000,3.0],[1e-4,1000,0.0]],"floor":1e-3,"online_settings":{"cut":1e-4,"K":1000,"la":1,"lag":1},
"main_comparison":"fresh: failures of the offline version over both round counts and bases, against the version without found groups (exact McNemar) and against the Google decoder with the fewest failures",
"runs":{"fresh":{"chip":"72","patch":P,"sample":"sample_07","models":mod('sample_07'),"shots":{"7":[0,50000],"19":[0,50000]},"online":True,"out":"g4test"},
 "used":{"chip":"72","patch":P,"sample":"sample_11","models":mod('sample_11'),"shots":{str(r):[35000,50000] for r in range(5,51,5)},"online":False,"out":"g4used"}}}
for k,v in J["runs"].items(): v["models_sha256"]={b:sha(f) for b,f in v["models"].items()}
json.dump(J,open('FROZEN_google4.json','w'),indent=1); print(json.dumps(J["runs"],indent=0)[:900])
