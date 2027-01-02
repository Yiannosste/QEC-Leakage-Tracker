# Where the old tracker stands against the GNN-RNN

This note compares my earlier tracker with the GNN-RNN decoder of Lange et al. (arXiv:2610.03869) and lists what I got wrong. All numbers are for the 17 ibm_berlin d = 3 stability runs (Zenodo 23335425).

## The gap

Lange et al. ship the failure rate of their decoder per run (`results/ibm_stability_d3.json`, their test split, 10 000 shots per base run). My tracker was scored on other shots of the same runs, so the comparison below is rough. It is still clear.

| run | MWPM (theirs) | GNN-RNN | gain | MWPM (ours) | tracker X | gain |
|---|---|---|---|---|---|---|
| T = 5 | 0.1124 | 0.0903 | −20 % | 0.1105 | 0.1099 | −0.5 % |
| T = 10 | 0.0694 | 0.0671 | −3 % | 0.0736 | 0.0732 | −0.6 % |
| T = 20 | 0.0547 | 0.0500 | −9 % | 0.0588 | 0.0554 | −5.8 % |
| T = 50 | 0.0389 | 0.0303 | −22 % | 0.0394 | 0.0334 | −15 % |
| T = 100 | 0.0204 | 0.0133 | −35 % | 0.0228 | 0.0182 | −20 % |

The GNN-RNN wins at every length. At T = 100 it removes 35 % of the MWPM failures and mine removes 20 %. I reproduced their numbers with their released model on the same test shots (T = 5: 0.0904, T = 10: 0.0671, T = 20: 0.0499). So the baseline in this study is their own decoder, not a copy.

## What I got wrong

1. **I kept matching as the last step.** The tracker only changes edge weights. Matching then finds one most likely error set. It cannot add up evidence over many rounds the way a likelihood does. Every gain had to pass through that bottleneck.
2. **I trusted a given error model.** The tracker takes the shipped p_ij model as the truth for everything except leakage. That model over-predicts the detection fraction by 25 to 50 %. The tracker then explains the mismatch with fake leakage (F6 in `results/facts.md`).
3. **I modelled one mechanism.** One hidden bit per data qubit, flip rate 1/2, one global return rate. Real long-lived states also sit on measure qubits, and the error rate of the device drifts within a shot (see below). None of that fits in my model.
4. **I never used the labels.** The runs ship 100 000 labelled shots each. A label-free method is a strength when labels do not exist. Here they exist, and the competitor uses 80 % of them.
5. **I never ran the competitor.** The one comparison a referee asks for first was missing.

## What the data say about the task

In an X-type stability experiment the logical outcome is the product of the six X-check outcomes in the last round. Its true value is fixed. So each round gives one noisy reading of the same bit, and the detection events give every reading relative to the first one. Decoding is a vote over T readings.

I rebuilt the readings from the detection events and scored a plain majority vote:

| run | majority vote | MWPM | GNN-RNN |
|---|---|---|---|
| T = 5 | 0.100 | 0.111 | 0.090 |
| T = 20 | 0.064 | 0.058 | 0.050 |
| T = 100 | 0.036 | 0.023 | 0.013 |

A vote with no model at all beats MWPM at T = 5. It loses at T = 100 because the readings are not equally good:

- **The error rate drifts inside a shot.** The reading of round 0 is wrong 16 % of the time. At round 100 it is wrong 33 % of the time. Late rounds deserve a smaller weight.
- **Errors come in bursts.** The autocorrelation of the reading error is 0.24 at lag 1 and still 0.08 at lag 16 (T = 100). Independent errors would give zero.
- **With the rotated readout (α = 0.6) the bursts vanish** (0.03 at lag 1) and the base error rate is 0.38 to 0.44. That is why my tracker found nothing there.

A recent Google paper reports the same physics on Willow: long stability runs fail through data-qubit leakage to the third excited state, with a sum-of-exponentials decay (arXiv:2611.21578). So the bursts are a known mechanism, not a quirk of one chip.

## Where the GNN-RNN is weak

1. **It sees two rounds at a time.** A graph network encodes each window of two rounds into one vector, and a GRU carries everything else. A burst of 30 to 100 rounds has to survive in that one hidden state.
2. **It pools away identity.** The window vector is a mean over detection events. Which check fired matters for leakage, since a leaked qubit lights up its own neighbours again and again.
3. **It never sees the readings.** Its input is detection events only. The vote structure of the task has to be learned from scratch.
4. **It is trained through simulation first.** Stage 1 and 2 use models with no bursts and no drift. Stage 3 has to unlearn them.
5. **One model for 17 settings, with no input that says which setting.** It fails where the setting matters most: at T = 20 with α = 0.8 and 1.0 it is worse than MWPM (0.188 vs 0.186 and 0.369 vs 0.323).

These five points are the design brief for the new decoder.
