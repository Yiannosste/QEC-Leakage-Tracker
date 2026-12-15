# Against every strong offline decoder

So far the only rival was the GNN-RNN. A referee will ask for more: the best classical decoders and a modern transformer.
Here I run all of them on the same 110 007 test shots as my ensemble (Lange et al.'s split, seed 42).

## Rules

- Anything fitted is fitted on the train split. Choices are made on val. Every baseline is scored on test once.
- My networks were not touched. The ensemble is the same stack of StreamNet s1 and VoteNet v1 as in `results/test_main.json` (7309 failures, reproduced in `results/check_repro.json`).
- The classical decoders need an error model. The shipped p_ij model was fitted on all shots, test included. So I refit it on the train shots only, with the same estimator (Appendix E of arXiv:2502.17722). Its structure, 3 and 4 detector errors included, equals Lange's circuit template exactly.

## The decoders

| name | what it is | code |
|---|---|---|
| MWPM | PyMatching 2.4 on the train-refit model | `offline_baselines.py` |
| correlated matching | PyMatching with `enable_correlations` (two passes) | same |
| belief-matching | belief propagation, then matching on the updated weights (beliefmatching 0.2) | same |
| BP-OSD | min-sum BP plus ordered statistics, order 10 (ldpc 2.4) | same |
| max-likelihood | the exact most likely logical class under the refit model | `ml_sweep.py` |
| AlphaQubit-style | recurrent transformer, one token per check, as in Bausch et al. 2024; 131 649 weights | `aqnet.py`, `train_aq.py` |

Max-likelihood is exact, not approximate. I sum over all errors with a sweep in time: at any moment only 15 detectors are open, so the sum fits in 2¹⁵ numbers. On simulated data with the true model it beats every other classical decoder, as it must (4000 shots: 349 failures against 383 to 441).

Tesseract (a search decoder) is too slow here: up to 520 s for 4000 short shots. I left it out.

The AlphaQubit-style model gets the same data, sampler, optimiser and model selection as my networks. Two changes were needed to make it train at all, both chosen on val:
1. Trained on all 17 runs from the start, it gets stuck predicting the base rate of each run. So the first 5 epochs use T = 5, 10, 20 only.
2. Batches of T = 50 and 100 at learning rate 10⁻³ throw it back onto that plateau within ten steps. So after the warm start the rate drops to 2·10⁻⁴.

## Result on test

Failure rate per run. "Mine" is the stacked ensemble.

| run | MWPM (shipped) | GNN-RNN | MWPM | corr. | BM | BP-OSD | ML | AQ-style | mine |
|---|---|---|---|---|---|---|---|---|---|
| T5 | 0.1124 | 0.0904 | 0.1029 | 0.1011 | 0.1050 | 0.1089 | 0.1051 | 0.0929 | **0.0841** |
| T10 | 0.0694 | 0.0671 | 0.0670 | 0.0659 | 0.0675 | 0.0739 | 0.0688 | 0.0638 | **0.0575** |
| T20 | 0.0547 | 0.0499 | 0.0509 | 0.0514 | 0.0498 | 0.0577 | 0.0491 | 0.0464 | **0.0428** |
| T50 | 0.0389 | 0.0304 | 0.0389 | 0.0392 | 0.0361 | 0.0449 | 0.0344 | 0.0340 | **0.0241** |
| T100 | 0.0204 | 0.0133 | 0.0206 | 0.0205 | 0.0174 | 0.0261 | 0.0180 | 0.0183 | **0.0101** |
| T20 α0.15 | 0.0654 | 0.0558 | 0.0632 | 0.0630 | 0.0590 | 0.0642 | 0.0570 | 0.0530 | **0.0488** |
| T20 α0.3 | 0.0738 | 0.0580 | 0.0726 | 0.0692 | 0.0652 | 0.0748 | 0.0666 | 0.0610 | **0.0524** |
| T20 α0.45 | 0.0786 | 0.0670 | 0.0750 | 0.0752 | 0.0722 | 0.0846 | 0.0744 | 0.0710 | **0.0570** |
| T20 α0.6 | 0.1070 | 0.0936 | 0.1076 | 0.1044 | 0.0980 | 0.1144 | 0.1054 | 0.1032 | **0.0924** |
| T20 α0.8 | 0.1856 | 0.1882 | 0.1796 | 0.1794 | 0.1712 | 0.1986 | 0.1740 | 0.1772 | **0.1652** |
| T20 α1.0 | 0.3234 | 0.3688 | 0.3392 | 0.3418 | 0.3376 | 0.3526 | 0.3482 | 0.3366 | **0.3124** |
| T100 α0.15 | 0.0240 | 0.0156 | 0.0242 | 0.0224 | 0.0174 | 0.0288 | 0.0182 | 0.0192 | **0.0140** |
| T100 α0.3 | 0.0294 | 0.0192 | 0.0280 | 0.0278 | 0.0200 | 0.0348 | 0.0222 | 0.0220 | **0.0118** |
| T100 α0.45 | 0.0372 | 0.0240 | 0.0368 | 0.0364 | 0.0272 | 0.0454 | 0.0288 | 0.0250 | **0.0184** |
| T100 α0.6 | 0.0478 | 0.0324 | 0.0486 | 0.0472 | 0.0368 | 0.0714 | 0.0398 | 0.0376 | **0.0252** |
| T100 α0.8 | 0.0814 | 0.0764 | 0.0824 | 0.0830 | 0.0720 | 0.1148 | 0.0754 | 0.0734 | **0.0574** |
| T100 α1.0 | 0.2052 | 0.2432 | 0.2270 | 0.2340 | 0.2298 | 0.2636 | 0.2688 | 0.2002 | **0.1696** |
| **failures** | 9252 | 8722 | 9224 | 9200 | 8790 | 10355 | 9148 | 8451 | **7309** |

Paired against mine on the same shots. "Only it right" counts shots the baseline gets right and mine gets wrong. Per run: paired bootstrap 95 % interval of the relative change in failure rate.

| decoder | only it right | only mine right | McNemar p | runs where mine is significantly better | runs where it is |
|---|---|---|---|---|---|
| GNN-RNN | 2262 | 3675 | 10⁻⁷⁵ | 15 | 0 |
| MWPM | 2303 | 4218 | 10⁻¹²⁶ | 17 | 0 |
| correlated matching | 2346 | 4237 | 10⁻¹²¹ | 17 | 0 |
| belief-matching | 2267 | 3748 | 10⁻⁸² | 14 | 0 |
| BP-OSD | 2529 | 5575 | 10⁻²⁵⁷ | 17 | 0 |
| max-likelihood | 2222 | 4061 | 10⁻¹²⁰ | 16 | 0 |
| AlphaQubit-style | 1852 | 2994 | 10⁻⁶¹ | 16 | 0 |

Full per-run numbers: `results/offline_vs_ours.json`.

No baseline beats mine on any run. The gap is not significant on a few: belief-matching on T20 α0.6, T20 α0.8 and T100 α0.15; max-likelihood on T20 α0.8; the AlphaQubit-style model on T20 α0.15; the GNN-RNN on T20 α0.6 and T100 α0.15.

## What this tells me

**The error model is the ceiling, not the decoder.** Exact max-likelihood under the refit model makes 9148 failures. That is only 1 % fewer than MWPM. So no decoder that trusts this model can get much further. My networks learn from labels and never use the model. They make 20 % fewer failures than max-likelihood.

**A modern transformer helps, but less than my design.** The AlphaQubit-style model beats the GNN-RNN (8451 against 8722). It loses to mine on 16 of 17 runs, most at T = 50 and 100 (+41 % and +81 % failures). The gap grows with length. My guess: the product stream and parity read-out carry the logical bit through the rounds, and the transformer has to learn that from scratch. I have not tested this.

## Honest limits

- The AlphaQubit-style model is small (131 649 weights, 30 epochs on 4 CPU cores). The real AlphaQubit is larger and is pretrained on billions of simulated shots. A bigger budget could close part of the gap. I report what I could train under the same budget as mine.
- Correlated matching is worse than plain MWPM on the simulated memory sets. This is not my setup: on Stim's own generated d = 3 memory circuit, PyMatching 2.4 with correlations makes 882 failures against 772 without (40 000 shots). On the hardware it is level with MWPM.
- On the noisiest runs (α = 1.0) the refit model hurts: train-refit MWPM 0.2270 against 0.2052 with the shipped model. The refit estimator gets unstable when the detection fraction is high. I keep the train-only model anyway, since the shipped one has seen the test shots.
- The stability data has no leakage flags and no soft read-out. So no leakage-aware matching can run on it. In simulation, where the true leakage record exists, see `04_general_decoder.md` and below.

## The same baselines on the simulated leakage sets

These are the d = 3, 5, 7 memory sets of `04_general_decoder.md` (20 000 shots each, p = 3·10⁻³, τ = 10). The classical decoders get the leak-free model: they do not know about leakage. Failures out of 20 000:

| d | T | p_L | MWPM | corr. | BM | BP-OSD | ML | LeakFlag | oracle flags |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 10 | 0 | 438 | 494 | 381 | 356 | **322** | 474 |  |
| 3 | 10 | 0.001 | 832 | 872 | 733 | 697 | **599** | 915 | 919 |
| 3 | 10 | 0.002 | 1248 | 1301 | 1101 | 1076 | **970** | 1399 | 1376 |
| 3 | 20 | 0 | 802 | 929 | 658 | 646 | **538** | 810 |  |
| 3 | 20 | 0.001 | 1708 | 1784 | 1505 | 1418 | **1268** | 1861 | 1844 |
| 3 | 20 | 0.002 | 2566 | 2674 | 2366 | 2220 | **1980** | 2761 | 2707 |
| 3 | 50 | 0 | 1969 | 2181 | 1588 | 1497 | **1321** | 2020 |  |
| 3 | 50 | 0.001 | 3944 | 4138 | 3539 | 3454 | **3040** | 4238 | 4131 |
| 3 | 50 | 0.002 | 5546 | 5654 | 5103 | 4972 | **4506** | 5864 | 5785 |
| 5 | 10 | 0 | 137 | 86 | **85** |  |  | 122 |  |
| 5 | 10 | 0.001 | 489 | 375 | **341** |  |  | 325 | 262 |
| 5 | 10 | 0.002 | 922 | 836 | **763** |  |  | 612 | 477 |
| 5 | 20 | 0 | 261 | 155 | **148** |  |  | 256 |  |
| 5 | 20 | 0.001 | 1248 | 1086 | **964** |  |  | 842 | 740 |
| 5 | 20 | 0.002 | 2400 | 2224 | **1989** |  |  | 1610 | 1354 |
| 5 | 50 | 0 | 710 | 424 | **395** |  |  | 679 |  |
| 5 | 50 | 0.001 | 3460 | 3101 | **2901** |  |  | 2512 | 2207 |
| 5 | 50 | 0.002 | 5858 | 5462 | **5214** |  |  | 4425 | 3860 |
| 7 | 10 | 0 | 41 | **22** | **22** |  |  | 36 |  |
| 7 | 10 | 0.001 | 337 | 252 | **229** |  |  | 161 | 122 |
| 7 | 10 | 0.002 | 712 | 592 | **513** |  |  | 335 | 254 |
| 7 | 20 | 0 | 91 | **36** | 53 |  |  | 82 |  |
| 7 | 20 | 0.001 | 1012 | 869 | **782** |  |  | 508 | 403 |
| 7 | 20 | 0.002 | 2311 | 2122 | **1896** |  |  | 1127 | 866 |
| 7 | 50 | 0 | 227 | **92** |  |  |  | 218 |  |
| 7 | 50 | 0.001 | 3378 | **2879** |  |  |  | 1788 | 1482 |
| 7 | 50 | 0.002 | 6449 | 6092 | **5617** |  |  | 4152 | 3206 |

Bold: the best offline decoder. LeakFlag and oracle flags are the reweighted matching of `04_general_decoder.md`.

Three things stand out.

1. **At d = 3 max-likelihood is the bar.** Blind to leakage, it makes 30 % fewer failures than matching given the true leakage record (970 against 1376 at T = 10, p_L = 2·10⁻³).
2. **Without leakage, belief-matching and correlated matching beat LeakFlag by far at d = 5 and 7** (d = 7, T = 50: 92 against 218). Plain MWPM is a weak bar.
3. **With leakage, LeakFlag still beats every offline decoder at d = 5 and 7** (d = 7, T = 20, p_L = 2·10⁻³: 1127 against 1896 for belief-matching). So leakage information is worth more than a better decoder there.

BP-OSD and max-likelihood are too slow above d = 3. Belief-matching on two d = 7, T = 50 sets is still running.

Per-shot failure indices for every set: `results/offline_memory_leak.json`, keys as in `results/leak_test_lf1.json`.
