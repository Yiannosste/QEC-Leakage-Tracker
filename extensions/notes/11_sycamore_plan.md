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
