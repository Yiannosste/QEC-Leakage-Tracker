# Sycamore: what I decided before training

I fix these rules now, before any result, so I cannot pick them later.

- **Data.** Google's Sycamore memory runs (Zenodo 6804040): d = 3 at four places on the chip, d = 5 at one, X and Z, 1 to 25 rounds, 50 000 shots each. Leakage is not removed from the data qubits.
- **Split.** The same as Google and AlphaQubit. Train on the even shots and test on the odd ones, then the other way round. Inside the training half, 5120 shots per run are for validation.
- **Models.** The recipe of ibm_berlin, not tuned again. One model per place, basis and fold, for all rounds together. I train it with and without PriorNet and report both, whatever they show.
- **Limits.** d = 3: exact ML on all checks. d = 5: exact ML on the checks of the measured basis only.
- **Metric.** Logical error per round, from a straight-line fit of log(1 − 2E). First I run the fit on Google's own predictions. It must give the published numbers (tensor network: 3.028 % at d = 3, 2.915 % at d = 5). **Checked before any training:** an unweighted fit misses them (3.06 % and 2.98 %). A fit weighted by the shot noise of each point, from round 3 on, gives 3.028 % and 2.914 %. I use that one for every decoder.
- **Test.** Scored once per model, after all models of that distance are trained.
- **Rivals.** Published: AlphaQubit 2.901 % (d = 3) and 2.748 % (d = 5). Shot by shot: the predictions Google ships with the data.

Code: `code/syc_io.py`, `code/train_syc.py`.

## Result, d = 3

32 models trained, each scored on test once. Logical error per round, mean over 4 places, 2 bases and 2 folds:

| decoder | error per round |
|---|---|
| mine, with PriorNet | 2.887 % |
| mine, fixed noise model | 2.891 % |
| AlphaQubit (published) | 2.901 % |
| tensor network (Google) | 3.027 % |
| belief-matching (Google) | 3.118 % |
| correlated matching (Google) | 3.495 % |
| MWPM (Google) | 4.010 % |

- Both versions beat the tensor network in 16 of 16 cases. Over all 5.2 million test shots the fixed model makes 1 253 815 errors and the tensor network 1 280 331, paired McNemar p < 1e-300.
- Against AlphaQubit this is a tie. The gap is 0.01 points, and I do not have its predictions, so I cannot test it shot by shot.
- AlphaQubit needs up to 2 billion simulated shots first and averages 20 networks. My fixed model uses only the chip's own shots and has no neural network.
- PriorNet adds almost nothing here (2.887 against 2.891 %).

## Change of plan for d = 5, before any d = 5 test score

25 December. The training machine went to sleep twice and could hold only one d = 5 model in memory, so no model finished. I now train the four models with the fixed noise model first, one at a time, with the same settings and from the start. The four PriorNet models wait. At d = 3 PriorNet added almost nothing on this chip. The test of the fixed models no longer waits for them. I have seen validation errors of one unfinished model, and no test errors.
