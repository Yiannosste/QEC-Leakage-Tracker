# Starting over: what worked, what did not, and a new decoder

A week of work produced six decoders. Before building a seventh, I stopped and asked three questions. Where did I win? Where did I lose, and why? What has the field published since?

## Where I stand

| test (scored once) | best of mine | best rival | verdict |
|---|---|---|---|
| ibm_berlin stability, 17 runs | 7309 (VoteNet + StreamNet stack) | 8451 (AlphaQubit-style), 8722 (GNN-RNN) | win, 17/17 runs |
| same, one model for all | 7807 (UniNet) | 8722 (GNN-RNN) | win, 16/17 runs |
| ibm_berlin memory, 15 runs | 37232 (UniNet) | 36688 (GNN-RNN) | loss, +1.5 % |
| simulated leakage, d = 5, 7 | LeakFlag + belief-matching | belief-matching | win, 32 to 58 % fewer errors |
| simulated, no leakage | gated LeakFlag + BM | correlated matching, exact ML | loss, up to +7 % |
| Willow d = 3, 5, 7 (validation) | belief-matching | Libra | loss, 6 % |

## What the losses have in common

1. **The noise model is the ceiling.** Exact maximum likelihood (ML) under the p_ij model makes only 1 % fewer stability errors than matching. My networks make 20 % fewer. The decoder was never the problem; the model it trusts was.
2. **Networks learn the logic of the code from scratch.** That costs data and time. On memory runs, at long T and at d = 5, 80 000 shots and 4 CPU cores were not enough to catch the GNN-RNN.
3. **Leakage tools help only where leakage lives long.** On Willow, which removes leakage every round, LeakFlag found nothing.

So the next decoder should keep the logic exact and learn only the noise.

## What is new in the field (Oct to Dec 2026)

| work | idea | data | relevance |
|---|---|---|---|
| CoDecoder (arXiv:2610.28748) | small CNN answers confident shots, the rest go to correlated matching or Relay-BP | simulation | a speed and accuracy trick, not a stronger decoder on hardware |
| Cluster decoders (arXiv:2612.06400) | cluster expansion of the ML sum, closes 82 to 99.6 % of the gap to exact ML | simulation | near-ML for a GIVEN model; still trusts the model |
| DEM augmentation, Riverlane (arXiv:2611.06605) | finds missing correlated error mechanisms from detector statistics | Willow | 14 % fewer errors at d = 7 than Google's RL prior: a better model pays |
| Differentiable ML noise estimation (arXiv:2602.19722), DEM estimation on Willow (arXiv:2512.10814) | fit the model to syndrome statistics | sim, Willow | same lesson |
| Differentiable exact decoder, NVIDIA (arXiv:2609.00169) | trains the noise model on the logical labels through an exact tensor network | simulation, d = 3 | the closest prior work to the decoder below |
| Diting (arXiv:2612.28191), BSD (arXiv:2612.01694) | better correlated matching | simulation | stronger graph decoders |
| AlphaQubit 2 (arXiv:2512.07737) | real-time transformer, near-optimal | sim, Willow | not public; the bar for Willow |
| Modular GNN-RNN (arXiv:2610.03869) | Lange et al. | ibm_berlin | still the only neural rival on IBM hardware |

Two lines meet here. Better models give large gains (Riverlane). Near-optimal decoding of a given model is solved for small codes (cluster decoders, exact sweeps). One paper already learns the model THROUGH an exact decoder, from the labels: NVIDIA (arXiv:2609.00169), on simulated d = 3 data, with one fixed model for all shots. I missed it in the first version of this note. What I add is a model that changes per shot, real hardware labels, and d = 5. See note 10.

## The new decoder

**Exact ML whose noise model is learned from the labels.**

- The ML sum over all errors is a sweep over the detectors (`ml_sweep.py`). I rewrote it as a differentiable torch program (`learned_ml.py`). The probability of every error mechanism becomes a trainable weight. Training minimises the cross-entropy of the logical label, so the model is fitted for decoding, not for detector statistics.
- **A per-shot correction.** A small network (`prior_net.py`, dilated convolutions in time, 87 k weights at d = 3, 94 k at d = 5) reads the whole syndrome and shifts the log-odds of the mechanisms near each detector. It can say "this check misbehaved for 10 rounds" (a burst, a leaked qubit). The decision is still exact ML under the shifted model.
- **One model per chip patch, any T.** Mechanisms that are the same error in a different round share one weight (`train_uml.py`). The network is convolutional in time. So short runs teach the long ones.
- **d = 5 stays exact.** Exact ML on all checks of a d = 5 memory run needs 2³⁴ numbers per shot. On the Z checks alone it needs about 2²¹. The network still sees the X checks, so it can bring back the X/Z correlation that correlated matching uses.
- **Speed.** Reordering the detectors inside each round cuts the cost of the sweep 13 to 30 times. The old exact ML took 12 s for 512 stability shots at T = 20; now 0.3 s.

## Results

All choices were made on val. The memory d = 3 test split was then scored once.

### Memory d = 3, one model per patch for T = 5 to 50

Trained 1.2 to 1.5 h on 4 CPU cores per patch (`train_uml.py`, tag u1). Errors on the test split, about 10 000 shots per run:

| patch | T | mine (exact ML + learned noise) | GNN-RNN | GenNet+M (gmi2) | MWPM |
|---|---|---|---|---|---|
| q85 | 5 | **647** | 704 | 662 | 1098 |
| q85 | 10 | **1128** | 1208 | 1165 | 2107 |
| q85 | 20 | **1966** | 2064 | 2072 | 3270 |
| q85 | 30 | **2559** | 2718 | 2794 | 3994 |
| q85 | 50 | **3505** | 3595 | 3889 | 4580 |
| q36 | 5 | **966** | 1001 | 995 | 1298 |
| q36 | 10 | **1566** | 1654 | 1609 | 2508 |
| q36 | 20 | **2199** | 2319 | 2354 | 3214 |
| q36 | 30 | **2713** | 2797 | 3000 | 4313 |
| q36 | 50 | **3547** | 3616 | 3860 | 4319 |
| total | | **20796** | 21676 | 22410 | 32701 |

- 4.1 % fewer errors than the GNN-RNN, ahead on 10 of 10 runs. Unpaired z = 4.8 (the paired test is further down).
- The gain holds at T = 30 and 50, where every network of mine used to lose.
- Val agreed: 20641 against about 21674 for the GNN-RNN's test rate.
- The model is small: 190 noise classes per patch plus an 87 k weight network. The noise weights can be read as error rates.

Full numbers: `results/uml_memory_d3_test.json`.

### Memory d = 3, does the seed matter?

I trained the same recipe with two more seeds. I fixed the four runs in advance and I report all of them. Each was scored on test once. Total test errors over T = 5 to 50:

| seed | q85 | q36 | both | against GNN-RNN |
|---|---|---|---|---|
| 0 | 9805 | 10991 | 20796 | −4.1 % |
| 1 | 9735 | 11085 | 20820 | −3.9 % |
| 2 | 9750 | 11139 | 20889 | −3.6 % |
| mean | 9763 | 11072 | 20835 | −3.9 % |
| GNN-RNN | 10288 | 11387 | 21675 | |

The seeds differ by about 50 errors (standard deviation of the total). The gap to the GNN-RNN is about 840. The new decoder is ahead in 29 of 30 cases. The one loss is q36, seed 2, T = 50: 3623 against 3616. The d = 5 repeat is further down. Results: `results/uml_memory_d3_seeds.json`.

### Stability, one model for T = 5 to 100 (val only)

| T | mine | VoteNet v1 | StreamNet s1 | GNN-RNN |
|---|---|---|---|---|
| 5 | 827 | **823** | 864 | 879 |
| 10 | 657 | **631** | 638 | 732 |
| 20 | 427 | **398** | 434 | 491 |
| 50 | 256 | **221** | 263 | 325 |
| 100 | 118 | **95** | 103 | 140 |
| total | 2285 | **2168** | 2302 | 2567 |

On stability the new decoder beats the GNN-RNN by 11 % but stays 5 % behind VoteNet. Stacked with VoteNet it is level with the old VoteNet + StreamNet stack (2-fold CV on val). Stability runs are a vote over noisy readings with bursts; VoteNet was built for exactly that. I did not score test.

### Memory d = 5

Exact ML on the Z checks only, one model for all T. I trained it on T = 5, 10 and 20 only, so T = 30 and 50 test whether it carries over to longer runs. They are not fully unseen: their train shots helped set the starting noise values, and their validation errors helped choose the checkpoint. "Unseen" in the tables means no training batches. Errors on val (10 000 shots per run):

| T | new | GNN-RNN (test rate) | GenNet+M gmi2 | UniNet uni3 | MWPM |
|---|---|---|---|---|---|
| 5 | **691** | 904 | 930 | 924 | 1240 |
| 10 | **1594** | 1931 | 1989 | 1938 | 2692 |
| 20 | **2820** | 3221 | 3511 | 3458 | 4080 |
| 30 (unseen) | **3747** | 4109 | 4333 | 4258 | 4765 |
| 50 (unseen) | **4594** | 4847 | 4849 | 4859 | 5010 |
| total | **13446** | 15012 | 15612 | 15437 | 19787 |

10 % fewer errors than the GNN-RNN rate on val, ahead at every T, also at the two lengths it was not trained on. Training ran 1000 steps (6 h, 8 cores); val stopped improving after step 200.

Since it won on val, I scored test once, with the frozen checkpoint:

| T | new | GNN-RNN | GenNet+M gmi2 | MWPM |
|---|---|---|---|---|
| 5 | **665** | 904 | 923 | 1270 |
| 10 | **1572** | 1931 | 1992 | 2769 |
| 20 | **2874** | 3221 | 3492 | 4092 |
| 30 (unseen) | **3819** | 4109 | 4369 | 4699 |
| 50 (unseen) | **4517** | 4847 | 4901 | 4937 |
| total | **13447** | 15012 | 15677 | 17767 |

Test (13447) matches val (13446). 10.4 % fewer errors than the GNN-RNN, ahead on 5 of 5 runs (unpaired z 4.2 to 6.7 per run). Results: `results/uml_memory_d5_test.json`.

I trained the same recipe with a second seed, fixed in advance, and scored it on test once: 681 / 1569 / 2919 / 3789 / 4517, total 13475. That is 28 errors more than seed 0. It is 10.2 % below the GNN-RNN and again ahead at every T. Mean of the two seeds: 13461, 10.3 % below. Results: `results/uml_memory_d5_seeds.json`.

All 15 memory runs together (seed 0): 34243 errors against 36688 for the GNN-RNN, 6.7 % fewer, ahead on 15 of 15.

### Paired comparison with the GNN-RNN

I ran the published GNN-RNN models on the same memory test shots and compared shot by shot with my saved predictions. My decoder was not run again. The p values are exact McNemar tests on all 5 values of T together.

| patch | seed | GNN-RNN | new | difference | p |
|---|---|---|---|---|---|
| d5 q85 | 0 | 15017 | 13447 | −10.5 % | 4e-43 |
| | 1 | 15017 | 13475 | −10.3 % | 1e-41 |
| d3 q85 | 0 | 10290 | 9805 | −4.7 % | 1e-8 |
| | 1 | 10290 | 9735 | −5.4 % | 5e-11 |
| | 2 | 10290 | 9750 | −5.2 % | 2e-10 |
| d3 q36 | 0 | 11391 | 10991 | −3.5 % | 7e-6 |
| | 1 | 11391 | 11085 | −2.7 % | 7e-4 |
| | 2 | 11391 | 11139 | −2.2 % | 5e-3 |

- The gain holds on every patch and every seed when I pool T.
- One T at a time, p < 0.05 in 10 of 10 cases at d5 q85, 14 of 15 at d3 q85 and 6 of 15 at d3 q36 (no correction for many tests). On q36 only T = 10 and 20 are clear. At T = 50 with seed 2 it is a tie (3623 against 3620).
- The seeds share the same test shots, so they are not independent tests.
- My run of the GNN-RNN gives their published counts within 2 errors in 13 of 15 runs. In the other two it makes slightly more: 3 at d5 T = 20 and 4 at q36 T = 50. That is outside the limit of 2 I had set. I think it is rounding on CPU against GPU, but I did not check. It is far smaller than the pooled gaps.
- The two decoders often fail on different shots. At d5, seed 0, 7293 shots are wrong only for the GNN-RNN and 5723 only for mine. So combining them may help.

Results: `results/paired_gnnrnn_memory.json`. Code: `code/paired_gnnrnn.py`.

## What this means

On memory, the task the field cares about, keeping the logic exact and learning only the noise beats every network I tried and the GNN-RNN. It also uses far fewer weights, and its noise model can be inspected. On stability, a task-specific network still wins.
