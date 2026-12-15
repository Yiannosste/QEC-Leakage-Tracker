# Stability decoding is a vote: a reliability-weighted recurrent decoder for hardware with bursts and drift

**Draft.** Test numbers come from `results/test_main.json` and `results/sim_test.json`. Every validation number is marked as such.

## Abstract

A stability experiment asks a decoder one question: is the measured product of all checks of one type right? I show that this is the decoding of a repetition code in time. The T rounds give T noisy readings of one bit, and the decoder has to vote. On the IBM device `ibm_berlin` the readings are far from independent. Their error rate drifts from 16 % to 33 % within a shot, and errors come in bursts. The right receiver for such a channel is a vote in which every round is weighted by its estimated reliability.

I build two small recurrent networks on this idea. The vote network casts one vote per round. StreamNet keeps one stream per check, lets the checks exchange information by attention, and combines per-check votes with the parity rule of LDPC decoding. Both are trained in one stage on hardware shots only.

I use the 17 published runs: d = 3, T = 5 to 100, with and without rotated readout. I compare against the released GNN-RNN decoder of Lange et al. on the same held-out test shots. The average of my two networks has a lower failure rate in all 17 settings. The 95 % interval excludes zero in 15 of them. Over 110 007 test shots it makes 7 309 errors. The GNN-RNN makes 8 722 and matching 9 252, so the gain is 16 % and 21 %. It has 363 000 parameters, 4.4 times fewer than the GNN-RNN.

In simulation the networks cast almost no vote in rounds where a data qubit is leaked, although they are never told about leakage.

I also report the limits. In a simulation with known leakage, matching with the true leakage record stays ahead of my network. On memory experiments the same recipe is ahead only for short runs.

## 1. Introduction

A stability experiment tests whether a surface code can move logical information through space, as lattice surgery does (Gidney, 2022). The patch has no logical qubit. Instead, the product of all checks of one type has a fixed value, and the decoder must say whether the measured product is right. The failure rate falls with the number of rounds T, so time plays the role of distance.

Lange et al. (arXiv:2610.03869) ran d = 3 stability experiments on the IBM device `ibm_berlin` and decoded them with a graph neural network followed by a recurrent network (GNN-RNN). Their decoder beats minimum-weight perfect matching (MWPM) on most settings. They released the data and the trained model, so their decoder can be run on the exact shots they used.

I ask one question: what is the structure of this decoding task, and does a decoder built on that structure beat a general one?

The answer has three parts.

1. **The task is a vote.** The detection events give T noisy readings of one bit. Decoding a stability experiment is decoding a repetition code of length T (Section 3). This is exact.
2. **The channel has memory.** On the chip, the error rate of a reading drifts from 16 % to 33 % within one shot. Errors also come in bursts (Section 4). Communication theory calls this a Gilbert-Elliott channel. Its optimal receiver is a vote in which each round is weighted by its estimated reliability.
3. **Two small networks built on the vote beat the GNN-RNN.** Their average has a lower failure rate on all 17 runs of the test split, with 16 % fewer errors in total. Together they have 363 000 parameters, 4.4 times fewer than the GNN-RNN. They train in one stage on hardware data only and never see a simulated shot (Sections 5 and 6).

I also report what does not work. A hidden Markov receiver with 150 parameters comes close to the GNN-RNN at native noise. It breaks when the readout is rotated, and Section 5.3 explains why. In simulation, matching that knows the true leakage record beats my network (Section 7). On memory experiments the recipe wins only for short runs (Section 8).

## 2. Data and baselines

**Data.** The 17 runs of Lange et al. (Zenodo 23335425). Five runs use the native readout: T = 5, 10, 20, 50, 100, with 100 000 shots each. The other twelve add a rotation R_X(α) before each ancilla readout, at T = 20 and T = 100, with α ∈ {0.15, 0.3, 0.45, 0.6, 0.8, 1.0} and 50 000 shots each. The rotation flips an outcome with probability sin²(α/2), so α sets the measurement error rate. The patch has 7 data qubits, 6 X-type checks and 2 Z-type checks. Ancillas are not reset between rounds.

**Split.** I use the split of Lange et al.: 80 % train, 10 % validation, 10 % test, with the same seed. It is drawn separately for shots with and without detection events. A shot without detection events is always decoded as "no flip". All choices (architecture, epoch, ensemble) use the validation split. The test split is scored once.

**Baselines.**
- *MWPM*: PyMatching on the pairwise error model shipped with each run.
- *GNN-RNN*: the released model `ibm_stability_d3.pt`, run with the released code. On the test split it reproduces the published failure rates on all 17 runs (for example T = 5: 0.0904 against 0.0903; T = 100: 0.0133 against 0.0133).

**Statistics.** All decoders are scored on the same test shots. For each decoder I report the failure rate with a Wilson 95 % interval. Against a baseline I report the relative change with a paired bootstrap interval. I also give the exact McNemar test on the shots where two decoders disagree.

## 3. Stability decoding is a repetition code in time

Let m_c(r) ∈ {0, 1} be the outcome of X check c in round r, for r = 0 … T − 1, and let

s_r = ⊕_c m_c(r)

be the product reading of round r. The product of all X checks acts trivially on the data qubits. So the true value of s_r is the same in every round, and a data-qubit error never changes it. Only errors on the measurement itself do: a wrong ancilla outcome, an error inside the check circuit, or a leaked qubit that scrambles its checks.

The detection event of check c in round r ≥ 1 is m_c(r) ⊕ m_c(r − 1). Summing the detection events of all X checks up to round r gives

q_r = s_r ⊕ s_0.

So the detection events hand the decoder every reading relative to the first one. The logical outcome is the last reading, s_{T−1}. Writing e_r for the error of reading r, the decoder knows q_r = e_r ⊕ e_0 for all r and must output e_{T−1} = q_{T−1} ⊕ e_0.

**The only unknown is e_0, one bit.** Under the hypothesis e_0 = 0 the error sequence is q; under e_0 = 1 it is the complement of q. The decoder has to decide which of the two sequences is the more likely noise. If errors were independent with rate ε < 1/2, the answer would be a majority vote over q. This is the decoding of a repetition code of length T, with the T rounds as the T symbols.

Two consequences follow.

- *Raw outcomes must not be inputs.* The label is a function of the raw outcomes of the last round. A fair decoder sees only detection events and quantities derived from them, such as q_r. All decoders here obey this.
- *Matching is not the natural algorithm.* Matching finds the single most likely error set. A vote adds up evidence from all rounds. On a channel with memory the two differ.

A majority vote with no noise model at all already beats MWPM at T = 5 (0.100 against 0.111, all shots). It loses at T = 100 (0.036 against 0.023), and the next section shows why.

## 4. The channel on the chip

With the label, the error of every reading is known: e_r = q_r ⊕ q_{T−1} ⊕ e_{T−1}. I measured its statistics on the T = 100 run.

- **Drift.** The reading of round 0 is wrong 16 % of the time. The reading of round 99 is wrong 33 % of the time.
- **Bursts.** The autocorrelation of e_r is 0.24 at lag 1 and 0.08 at lag 16. Independent errors would give zero.
- **Rotated readout.** At α = 0.6 the burst signature is gone (0.03 at lag 1) and the reading is wrong 38 to 44 % of the time. The product of six outcomes, each flipped with probability 0.087, is flipped with probability 0.34 before any other error.

Drift and bursts are what data-qubit leakage produces: a leaked qubit scrambles its checks until it returns, and the leaked population grows during a shot. Google report the same signature in long stability runs on Willow and trace it to leakage (arXiv:2611.21578). I do not need to name the mechanism. The decoder only needs the statistics.

A hidden state that switches slowly and sets the error rate is a **Gilbert-Elliott channel**. Three known results apply.

1. Memory raises capacity: such a channel carries more information than a memoryless one with the same average error rate (Mushkin and Bar-David, 1989). A decoder that assumes independent errors gives this up.
2. The best receivers estimate the channel state inside the decoder with a forward-backward pass and hand per-symbol reliabilities to the code (Eckford, Kschischang and Pasupathy, 2005).
3. A symbol known to be bad is an erasure, and a code corrects twice as many erasures as errors (Forney, 1966).

For a repetition code the optimal receiver is therefore a **reliability-weighted vote**. Round r votes for its reading with weight log((1 − ε_r)/ε_r). Here ε_r is the probability that reading r is wrong, given the whole shot. This is also the optimal rule for combining annotators of unequal quality (Nitzan and Paroush, 1982; Dawid and Skene, 1979). The problem left is to estimate ε_r, and the eight individual checks carry the evidence for it.

## 5. Decoders

All three decoders below output one number per shot: the log-odds that the first reading is wrong, e_0 = 1. All are trained on the label with the cross-entropy loss, on the hardware train split only. None uses a simulated shot or a fitted error model.

### 5.1 HMM vote: the textbook receiver

A hidden Markov model with K = 4 hidden modes. In each round the mode sets the probability that the reading is wrong. The transition matrix changes linearly with the round index, which lets the model follow the drift. Each round also emits a coarse summary of its detection events (how many X and Z checks fired), with a mode-dependent distribution. The output is the difference of the two log-likelihoods, for the error sequence q and for its complement.

I train the HMM on the decision, not on the data likelihood. Speech recognition made the same move in the 1980s (Bahl et al., 1986). A generative model with the wrong structure classifies better when its parameters are fitted to the classification. The model has about 150 parameters.

### 5.2 Vote network

A bidirectional GRU (2 layers, hidden size 96) reads the shot round by round. Its input per round is: the 8 detection events, the running value of each X check (the cumulative parity of its detection events), the running parity q_r, the round index, and the rotation angle α of the run. A small head turns the state of each round into one signed number, the vote of that round. The output is the sum of the votes.

The sum is the design choice. It forces the network into the shape of the optimal receiver of Section 4: per-round evidence with a learned, context-dependent weight. The recurrent state only has to estimate how reliable the current round is. It does not have to carry the answer through 100 steps.

The network has 300 000 parameters. The GNN-RNN has 1.6 million.

### 5.3 Two estimators of the same bit

The first reading error e_0 is the XOR of six bits: the first-round error of each X check. There are two ways to estimate it.

**A. Vote of products.** Form the product reading in every round and vote over rounds, as above. A data-qubit error flips two X checks at once, so the product never sees it. The price: the product of six noisy outcomes is far noisier than one outcome.

**B. Product of votes.** Estimate the first-round error of each check from that check's own sequence, then combine the six estimates. One check is much cleaner than the product. The price: data errors change the true value of a single check over time, so only the rounds before the first nearby data error help.

A is right when bursts and data errors dominate. B is right when single-check measurement errors dominate, which is the rotated readout. Matching behaves like B. This explains the pattern in the baselines. The HMM vote is a pure A estimator. It comes close to the GNN-RNN at α = 0 and is 1.6 to 1.9 times worse than matching at α = 0.8.

If check c reports log-odds L_c for its own bit, the log-odds of the XOR of the six bits are given by

tanh(L/2) = ∏_c tanh(L_c/2).

This is the check-node rule of LDPC decoding, often called box-plus. One unsure check makes the product unsure.

### 5.4 StreamNet

StreamNet keeps both estimators in one network. It has nine streams: one per check (six X, two Z) and one for the product reading. Each stream sees its own detection event, its own running value, the round index and α. One block does two things:

1. a bidirectional GRU runs along time, with weights shared by all streams;
2. the nine streams of the same round exchange information by self-attention.

Step 2 is what separate per-check models lack. It lets a check tell a data error (a neighbour fires in the same round) from a measurement error (nobody else fires).

After two blocks, a head gives one vote per stream and round. Votes are summed over rounds to L_A for the product stream and L_c for each X check, and the output is

logit = L_A + boxplus(L_1, …, L_6).

With hidden size 48 the network has 62 593 parameters, 25 times fewer than the GNN-RNN.

### 5.5 Training

AdamW with a one-cycle learning rate (peak 2 × 10⁻³), gradient clipping at 1, batches of 512 shots (vote network) or 256 and 128 shots (StreamNet, short and long runs). Each step draws one of the 17 runs at random. One model serves all 17 runs. The checkpoint with the lowest geometric-mean failure rate on the validation split is kept. Training takes two to three hours on four CPU cores, without a GPU.

## 6. Results on hardware

### 6.1 Main result

The table gives the failure rate on the test split. The ensemble is the weighted sum of the logits of the vote network and StreamNet. It has two weights and one offset per run, fitted on the validation split. I chose the ensemble as the main decoder on the validation split, before the test split was scored.

| run | shots | MWPM | GNN-RNN | vote network | StreamNet | ensemble | ensemble against GNN-RNN |
|---|---|---|---|---|---|---|---|
| T = 5 | 10002 | 0.1124 | 0.0904 | 0.0845 | 0.0873 | 0.0841 | -7.0 % [-11.1, -2.3] |
| T = 10 | 10002 | 0.0694 | 0.0671 | 0.0583 | 0.0599 | 0.0575 | -14.3 % [-19.7, -8.6] |
| T = 20 | 10001 | 0.0547 | 0.0499 | 0.0426 | 0.0446 | 0.0428 | -14.2 % [-20.7, -7.2] |
| T = 50 | 10000 | 0.0389 | 0.0304 | 0.0242 | 0.0268 | 0.0241 | -20.7 % [-29.0, -11.3] |
| T = 100 | 10000 | 0.0204 | 0.0133 | 0.0105 | 0.0117 | 0.0101 | -24.1 % [-37.3, -8.8] |
| T = 20, α = 0.15 | 5002 | 0.0654 | 0.0558 | 0.0482 | 0.0506 | 0.0488 | -12.5 % [-21.4, -2.8] |
| T = 20, α = 0.3 | 5000 | 0.0738 | 0.0580 | 0.0532 | 0.0554 | 0.0524 | -9.7 % [-17.7, -0.4] |
| T = 20, α = 0.45 | 5000 | 0.0786 | 0.0670 | 0.0602 | 0.0632 | 0.0570 | -14.9 % [-22.5, -7.1] |
| T = 20, α = 0.6 | 5000 | 0.1070 | 0.0936 | 0.0982 | 0.0954 | 0.0924 | -1.3 % [-8.0, +6.4] |
| T = 20, α = 0.8 | 5000 | 0.1856 | 0.1882 | 0.1864 | 0.1656 | 0.1652 | -12.2 % [-16.8, -7.4] |
| T = 20, α = 1.0 | 5000 | 0.3234 | 0.3688 | 0.3472 | 0.3158 | 0.3124 | -15.3 % [-18.8, -11.6] |
| T = 100, α = 0.15 | 5000 | 0.0240 | 0.0156 | 0.0132 | 0.0152 | 0.0140 | -10.3 % [-27.9, +11.0] |
| T = 100, α = 0.3 | 5000 | 0.0294 | 0.0192 | 0.0132 | 0.0144 | 0.0118 | -38.5 % [-52.2, -23.4] |
| T = 100, α = 0.45 | 5000 | 0.0372 | 0.0240 | 0.0196 | 0.0188 | 0.0184 | -23.3 % [-35.6, -9.4] |
| T = 100, α = 0.6 | 5000 | 0.0478 | 0.0324 | 0.0288 | 0.0272 | 0.0252 | -22.2 % [-33.3, -9.5] |
| T = 100, α = 0.8 | 5000 | 0.0814 | 0.0764 | 0.0678 | 0.0624 | 0.0574 | -24.9 % [-32.5, -17.2] |
| T = 100, α = 1.0 | 5000 | 0.2052 | 0.2432 | 0.2188 | 0.1698 | 0.1696 | -30.3 % [-34.5, -26.0] |
| failures | 110007 | 9252 | 8722 | 7975 | 7572 | 7309 | |

The last column is the relative change of the failure rate against the GNN-RNN on the same shots, with a paired bootstrap 95 % interval.

![Failure rate on the test split](fig_main.png)

![Change against the GNN-RNN](fig_gain.png)

What the numbers say:

- **All 17 settings.** The ensemble has a lower failure rate than the GNN-RNN and than MWPM in every run. Against the GNN-RNN the interval excludes zero in 15 of 17 runs. The two exceptions are T = 20 with α = 0.6 (−1.3 %) and T = 100 with α = 0.15 (−10.3 %, wide interval).
- **Total.** Over 110 007 test shots the ensemble makes 7 309 errors. The GNN-RNN makes 8 722 and MWPM 9 252. The ensemble avoids 16.2 % and 21.0 % of their errors.
- **Paired test.** On the shots where the ensemble and the GNN-RNN disagree, the ensemble is right 3 675 times and the GNN-RNN 2 262 times (exact McNemar p = 10⁻⁷⁵).
- **The gain grows with T.** At native readout it goes from 7 % at T = 5 to 24 % at T = 100. Longer shots give the vote more rounds to weight.
- **Strong rotation.** At α = 1.0 the GNN-RNN loses to MWPM at both T (T = 100: 0.243 against 0.205). The ensemble does not (0.170).

### 6.2 The two networks do different jobs

The vote network is the better single model at native readout and small α. StreamNet is the better one under strong rotation. There it cuts the failure rate of the vote network by up to 22 % (T = 100, α = 1.0: 0.170 against 0.219). This is the pattern of Section 5.3. The vote network is close to estimator A. StreamNet can also use estimator B, which is what the rotated readout needs.

Each network alone already makes fewer errors than the GNN-RNN in total: 7 975 for the vote network and 7 572 for StreamNet. Alone, neither is ahead in every run. The vote network is behind at T = 20 with α = 0.6 (+4.9 %), StreamNet at the same run (+1.9 %).

Adding MWPM as a third member changes nothing (7 306 errors).

The HMM vote makes 11 420 errors. It stays within about 5 % of the GNN-RNN at native readout (T = 20: 0.0473 against 0.0499) and fails under rotation (T = 100, α = 1.0: 0.374).

### 6.3 Ablations

These runs use a cheaper protocol: the seven T = 20 runs only, 12 epochs, validation split. They are not comparable with the table above.

| model | α = 0 | 0.15 | 0.3 | 0.45 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| MWPM | 0.0594 | 0.0632 | 0.0716 | 0.0732 | 0.1112 | 0.1810 | 0.3428 |
| GNN-RNN | 0.0491 | 0.0572 | 0.0616 | 0.0696 | 0.0970 | 0.1962 | 0.3634 |
| vote network | 0.0469 | 0.0556 | 0.0622 | 0.0742 | 0.1090 | 0.2068 | 0.3778 |
| vote network with parity read-out | 0.0464 | 0.0572 | 0.0612 | 0.0746 | 0.1086 | 0.2048 | 0.3776 |
| StreamNet without attention | 0.0561 | 0.0650 | 0.0740 | 0.1008 | 0.1654 | 0.2750 | 0.4088 |
| StreamNet | 0.0436 | 0.0538 | 0.0588 | 0.0660 | 0.0928 | 0.1658 | 0.3208 |
| StreamNet, hidden size 96 (4 times the parameters) | 0.0450 | 0.0534 | 0.0598 | 0.0670 | 0.0936 | 0.1716 | 0.3214 |
| StreamNet, 30 % of the training shots | 0.0432 | 0.0534 | 0.0620 | 0.0680 | 0.0910 | 0.1700 | 0.3196 |
| StreamNet, 10 % of the training shots | 0.0475 | 0.0536 | 0.0654 | 0.0702 | 0.1040 | 0.1770 | 0.3364 |

The runs with hidden size 96 and with 30 % of the shots stopped one epoch early (11 of 12), when the machine restarted.

Four things follow.

- The parity read-out alone gives nothing: a single recurrent state does not produce useful per-check votes.
- The streams without attention are worse than everything else. The gain of StreamNet comes from the exchange between checks in the same round.
- A wider network does not help. Capacity is not the limit at this size.
- The network needs few labels. With 30 % of the training shots (24 000 at α = 0, 12 000 per rotated run) it matches the full-data model within the noise. With 10 % it still beats MWPM in all seven runs and the GNN-RNN in four.

### 6.4 Second seed

The intervals above cover the sampling of test shots, not the randomness of training. To check the second, I trained both networks again with another seed, after the main result was fixed.

| errors on the test split | seed 0 | seed 1 |
|---|---|---|
| vote network | 7 975 | 7 876 |
| StreamNet | 7 572 | 7 607 |
| ensemble of the two | 7 309 | 7 281 |

The two seeds differ by about 1 %. The gain over the GNN-RNN is 16 %. The seed-1 ensemble is again below the GNN-RNN in all 17 runs, with the same two runs inside the interval.

Averaging all four networks gives 7 229 errors, 17.1 % fewer than the GNN-RNN and 21.9 % fewer than MWPM. I keep the two-network ensemble of seed 0 as the main result, because it was the one chosen before the test split was scored.

### 6.5 What the votes look like

The vote network outputs one number v_r per round, and the decision is their sum. The size |v_r| shows how much a round counts. I look at T = 100 on the 20 000 validation and test shots, where the truth of every reading is known from the label.

![Size of the votes](fig_votes.png)

- **The network abstains on bad rounds.** A reading is wrong in 29 % of the rounds. The mean vote is 0.32 when the reading is right and 0.04 when it is wrong, 8 times smaller. The size of the vote separates right from wrong readings with an AUC of 0.80. The round index alone gives 0.55.
- **Early rounds count more.** The mean vote falls from 1.1 in round 1 to 0.23 in round 60. This follows the drift of Section 4: early readings are cleaner.
- **In simulation the votes go silent under leakage.** I repeat the analysis for StreamNet on the simulated run with T = 50 and p_L = 5 × 10⁻³, where the leakage record is known. With no leaked data qubit the mean vote of the product stream is 0.76. With one leaked qubit it is 0.06, and the reading is then a coin flip (50 % wrong). The network was never told which rounds are leaked. The size of the vote detects a leak-free round with an AUC of 0.85.

One caution. The networks are bidirectional, so the vote of a round can use all other rounds. The votes are not independent pieces of evidence. This is why I report their size and not their sign.

## 7. Simulation with known leakage

On hardware nobody knows which qubit leaked. In simulation I do. I use it to ask how much of the possible gain the network gets.

**Setup.** The same d = 3 stability circuit with uniform circuit-level depolarising noise p = 6 × 10⁻³. Each data qubit leaks with probability p_L per round and stays leaked for a geometric time with mean 20 rounds. While leaked it flips each adjacent check outcome with probability 1/2. I generate 100 000 shots for each T and each p_L ∈ {0, 5 × 10⁻⁴, 2 × 10⁻³, 5 × 10⁻³}, with the same split as on hardware.

**Decoders.**
- *MWPM* with the exact leak-free circuit model.
- *HMM tracker + MWPM*: a hidden Markov model per data qubit estimates leakage from the detection events and reweights the matching graph. It is given the true p_L and lifetime.
- *Oracle + MWPM*: the same reweighting with the true leakage record of each shot. No real decoder has this.
- *StreamNet*: one model for all 20 settings, 12 epochs, not told p_L.

Failure rate on the test split (10 000 shots per cell):

| p_L | decoder | T = 5 | T = 10 | T = 20 | T = 50 | T = 100 | failures |
|---|---|---|---|---|---|---|---|
| 0 | MWPM | 0.0330 | 0.0018 | 0.0000 | 0.0000 | 0.0000 | 348 |
| 0 | StreamNet | 0.0390 | 0.0040 | 0.0001 | 0.0000 | 0.0000 | 431 |
| 0 | oracle + MWPM | 0.0330 | 0.0018 | 0.0000 | 0.0000 | 0.0000 | 348 |
| 0.0005 | MWPM | 0.0332 | 0.0059 | 0.0036 | 0.0015 | 0.0000 | 442 |
| 0.0005 | HMM tracker + MWPM | 0.0338 | 0.0064 | 0.0030 | 0.0011 | 0.0000 | 443 |
| 0.0005 | StreamNet | 0.0409 | 0.0088 | 0.0037 | 0.0010 | 0.0000 | 544 |
| 0.0005 | oracle + MWPM | 0.0313 | 0.0048 | 0.0014 | 0.0006 | 0.0000 | 381 |
| 0.002 | MWPM | 0.0436 | 0.0228 | 0.0149 | 0.0072 | 0.0015 | 900 |
| 0.002 | HMM tracker + MWPM | 0.0444 | 0.0215 | 0.0111 | 0.0027 | 0.0007 | 804 |
| 0.002 | StreamNet | 0.0466 | 0.0199 | 0.0104 | 0.0019 | 0.0008 | 796 |
| 0.002 | oracle + MWPM | 0.0382 | 0.0120 | 0.0063 | 0.0009 | 0.0002 | 576 |
| 0.005 | MWPM | 0.0617 | 0.0462 | 0.0396 | 0.0256 | 0.0102 | 1833 |
| 0.005 | HMM tracker + MWPM | 0.0678 | 0.0405 | 0.0281 | 0.0148 | 0.0038 | 1550 |
| 0.005 | StreamNet | 0.0676 | 0.0408 | 0.0278 | 0.0120 | 0.0032 | 1514 |
| 0.005 | oracle + MWPM | 0.0514 | 0.0246 | 0.0164 | 0.0076 | 0.0014 | 1014 |

What the numbers say:

- **With leakage and T ≥ 20, StreamNet beats plain MWPM.** At p_L = 5 × 10⁻³ and T = 100 it fails 3 times less often (0.0032 against 0.0102).
- **It reaches the level of the HMM tracker without being told the leakage parameters.** Over the 15 settings with leakage: 2 854 errors for StreamNet, 2 797 for the tracker, 3 175 for MWPM.
- **The oracle stays ahead.** It makes 1 971 errors. StreamNet closes about a quarter of the gap between MWPM and the oracle.
- **Without leakage, MWPM wins.** Here its error model is exact and the noise has no memory, so there is nothing for a learned vote to find. StreamNet is worse at T = 5 (0.039 against 0.033) and T = 10.

So the simulation does not show a win. It shows where the hardware gain comes from: structure that the matching model lacks. When the model is exact, matching is hard to beat at d = 3. The simulated StreamNet was trained for less than half as long as the hardware one. Its numbers may understate what the architecture can do here.

## 8. Does the recipe carry over to memory experiments?

A memory experiment is not a vote. The logical outcome is not a product of readings of one bit, so the reduction of Section 3 does not apply. I still tried the recurrent network with summed votes on the memory runs of the same device, as a first check. This part is exploratory.

**Setup.** Patch `memory_d3_q36`, T = 5, 10, 20, 30, 50. The network is the vote network of Section 5.2 without the reading q_r. Its input is the detection events and the running value of each check. One model for all five T, 300 000 parameters.

| T | 5 | 10 | 20 | 30 | 50 |
|---|---|---|---|---|---|
| MWPM (published, test) | 0.1298 | 0.2508 | 0.3214 | 0.4313 | 0.4319 |
| GNN-RNN (published, test) | 0.1001 | 0.1654 | 0.2319 | 0.2797 | 0.3616 |
| vote network (validation) | 0.093 | 0.156 | 0.223 | 0.282 | 0.376 |
| per-check streams with attention (validation) | 0.095 | 0.170 | 0.233 | 0.301 | 0.398 |

The comparison is not paired: my numbers are on the validation split, theirs on the test split. With that caveat, the vote network is ahead for T ≤ 20, level at T = 30 and behind at T = 50. It overfits after about 15 epochs, and dropout with weight decay does not help.

I also tried the StreamNet blocks here: one stream per check, attention between the checks of a round, and a pooled read-out (70 000 parameters). It is worse than the plain vote network at every T.

I read this as follows. The summed vote is the right shape for stability and only a regulariser for memory. For long memory runs the decoder has to track the Pauli frame through the whole shot, and the GNN-RNN does that better. Attention between checks without the graph of the code does not fix it. I have not scored the memory test split.

## 9. Related work

**Neural decoders.** AlphaQubit (Bausch et al., 2024) keeps one recurrent state per check and mixes the checks with attention. It decodes memory experiments on Sycamore and uses soft readout and leakage flags when the device provides them. StreamNet has the same skeleton at a much smaller size. The difference is the task structure: a product stream that carries the vote, and a parity read-out that combines per-check evidence by the LDPC rule. The GNN-RNN of Lange et al. encodes windows of two rounds with a graph network and carries the rest in a GRU. It is trained in three stages, two of them on simulated data.

**Leakage-aware matching.** Matching decoders can use leakage information by changing edge weights per shot. The weights come from flags (Suchara et al., 2015), from a hidden Markov model on each qubit (Varbanov et al., 2020), or from the detection pattern itself. All of them keep matching as the last step. Section 7 compares against the best case of this family in simulation: matching with the true leakage record. It stays ahead of my network there.

**Stability experiments.** Gidney (2022) introduced them and noted that time plays the role of distance. Google's recent study of long stability runs finds that leakage sets a floor on their failure rate (arXiv:2611.21578). To my knowledge, no earlier decoder treats the experiment as a repetition code over a channel with memory.

**Channels with memory.** The Gilbert-Elliott model (Gilbert, 1960; Elliott, 1963), its capacity (Mushkin and Bar-David, 1989) and joint estimation-decoding receivers (Eckford et al., 2005) are standard in communications. Deep unfolding (Hershey et al., 2014) and neural belief propagation (Nachmani et al., 2016) replace hand-set message weights with trained ones. The vote network is that idea applied to the Gilbert-Elliott receiver.

## 10. Limits

- **Two seeds.** Each network was trained twice. The spread is about 1 % of the errors, but two runs are a small sample.
- **Simulation is not a win.** With an exact error model and no leakage, matching beats StreamNet at d = 3 (Section 7).
- **One device, one distance.** All hardware results are for d = 3 on `ibm_berlin`. The vote picture holds for any distance, but I have no d = 5 stability data to test it.
- **Labels are required.** The decoders are trained on 80 000 labelled shots per run, although 30 % of them give the same result on the T = 20 runs (Section 6.3). A stability experiment gives labels for free, since the expected product is known. Logical operations inside an algorithm do not.
- **Bidirectional.** The networks read the whole shot before they answer. A real-time decoder would need a causal version with a short look-ahead.
- **The vote is exact only for stability.** In a memory experiment the outcome is not a product of readings of one bit. Section 8 tests the same network there and reports what happens.
