# Two ways to estimate the same bit

The first decoders (HMM vote and vote network) are built on the product reading q_r. On validation shots they tie or beat the GNN-RNN at native noise and lose badly once the readout is rotated. This note explains why, and what I changed.

## What failed

Validation split, failure rate:

| run | MWPM | GNN-RNN | HMM vote (150 parameters) |
|---|---|---|---|
| T = 20, α = 0 | 0.0594 | 0.0491 | 0.0487 |
| T = 100, α = 0 | 0.0225 | 0.0140 | 0.0148 |
| T = 20, α = 0.6 | 0.1112 | 0.0970 | 0.1454 |
| T = 100, α = 0.8 | 0.0786 | 0.0748 | 0.1610 |

At α = 0 a 150-parameter model matches a network with 1.6 million parameters. At α = 0.8 it is twice as bad as plain matching.

## Why

The bit to decide is s_0, the error of the first product reading. It is the XOR of six bits: the first-round measurement error of each X check. There are two ways to get it.

**A. Vote of products.** Multiply the six outcomes in every round, then vote over rounds. A data error flips two X checks at once, so the product never sees it. But the product of six noisy outcomes is much noisier than one outcome. The rotation R_X(α) flips each outcome with probability sin²(α/2). At α = 0.6 that is 0.087 per check, and 0.34 for the product of six. The readings become almost random. This matches the data: the product reading is wrong 38 to 44 % of the time at α = 0.6 (note 01).

**B. Product of votes.** Estimate each check's own first-round error from that check's own sequence, then combine the six estimates. One check alone is only 8.7 % noisy, so its vote is clean. But data errors change a check's true value over time, so only the rounds before the first nearby data error help.

The two estimators fail in opposite regimes. A is the right one when data errors and bursts dominate. B is the right one when single-check measurement errors dominate. Matching sits close to B, which is why it wins at large α.

## The rule for combining six estimates

If check c reports a log-likelihood ratio L_c for its own bit, the ratio for the XOR of the six bits is

tanh(L/2) = ∏_c tanh(L_c/2).

This is the check-node rule of LDPC decoding ("box-plus"). One unsure check makes the whole product unsure, as it should.

## What I built

**StreamNet** (`code/streamnet.py`). One recurrent stream per check, plus one stream for the product reading. In every layer the nine streams of a round exchange messages by attention, so a check can tell a data error (a neighbour fires in the same round) from a measurement error (nobody else fires). The read-out is

logit = L_A + boxplus(L_1, …, L_6),

where L_A is the summed vote of the product stream and L_c the summed vote of check c. The network has 63 000 parameters, 25 times fewer than the GNN-RNN.

First check on the seven T = 20 runs, validation split, after 5 of 12 epochs:

| α | MWPM | GNN-RNN | StreamNet |
|---|---|---|---|
| 0 | 0.0594 | 0.0491 | 0.0472 |
| 0.3 | 0.0716 | 0.0616 | 0.0618 |
| 0.6 | 0.1112 | 0.0970 | 0.0962 |
| 0.8 | 0.1810 | 0.1962 | 0.1714 |
| 1.0 | 0.3428 | 0.3634 | 0.3364 |

It is at or ahead of both baselines at every angle, including the two where the GNN-RNN loses to matching. These are validation numbers from an unfinished run. The test numbers come from `code/benchmark.py` once training is done.

I also tried the same idea with seven small HMMs and the box-plus rule (`code/hmmvote.py --factorial AB`). It cuts the failure rate at α = 0.6 from 0.145 to 0.117, still behind matching (0.111). Separate per-check models cannot see which neighbour fired, and that seems to be the missing piece.
