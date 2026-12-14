# Stability decoding is a vote: a reliability-weighted recurrent decoder for hardware with bursts and drift

**Draft.** Numbers marked [test] come from `results/test_main.json`. Everything else is on the validation split and says so.

## Abstract

[written last, see the end of the file]

## 1. Introduction

A stability experiment tests whether a surface code can move logical information through space, as lattice surgery does (Gidney, 2022). The patch has no logical qubit. Instead, the product of all checks of one type has a fixed value, and the decoder must say whether the measured product is right. The failure rate falls with the number of rounds T, so time plays the role of distance.

Lange et al. (arXiv:2610.03869) ran d = 3 stability experiments on the IBM device `ibm_berlin` and decoded them with a graph neural network followed by a recurrent network (GNN-RNN). Their decoder beats minimum-weight perfect matching (MWPM) on most settings. They released the data and the trained model, so their decoder can be run on the exact shots they used.

I ask one question: what is the structure of this decoding task, and does a decoder built on that structure beat a general one?

The answer has three parts.

1. **The task is a vote.** The detection events give T noisy readings of one bit. Decoding a stability experiment is decoding a repetition code of length T (Section 3). This is exact.
2. **The channel has memory.** On the chip, the error rate of a reading drifts from 16 % to 33 % within one shot and errors come in bursts (Section 4). Communication theory calls this a Gilbert-Elliott channel. Its optimal receiver is a vote in which each round is weighted by its estimated reliability.
3. **A small network that casts one vote per round beats the GNN-RNN.** It has 5 times fewer parameters, trains in one stage on hardware data only, and never sees a simulated shot (Sections 5 and 6).

I also report what does not work: a hidden Markov receiver with 150 parameters matches the GNN-RNN at native noise but breaks when the readout is rotated, and Section 5.3 explains why.

## 2. Data and baselines

**Data.** The 17 runs of Lange et al. (Zenodo 23335425): T = 5, 10, 20, 50, 100 with 100 000 shots each, and T = 20 and T = 100 with a rotation R_X(α) before each ancilla readout, α ∈ {0.15, 0.3, 0.45, 0.6, 0.8, 1.0}, 50 000 shots each. The rotation flips an outcome with probability sin²(α/2), so α sets the measurement error rate. The patch has 7 data qubits, 6 X-type checks and 2 Z-type checks. Ancillas are not reset between rounds.

**Split.** I use the split of Lange et al.: 80 % train, 10 % validation, 10 % test, drawn with the same seed, separately for shots with and without detection events. A shot without detection events is always decoded as "no flip". All choices (architecture, epoch, ensemble) use the validation split. The test split is scored once.

**Baselines.**
- *MWPM*: PyMatching on the pairwise error model shipped with each run.
- *GNN-RNN*: the released model `ibm_stability_d3.pt`, run with the released code. On the test split it reproduces the published failure rates on all 17 runs (for example T = 5: 0.0904 against 0.0903; T = 100: 0.0133 against 0.0133).

**Statistics.** All decoders are scored on the same test shots. I report the failure rate with a Wilson 95 % interval, the relative change against a baseline with a paired bootstrap interval, and the exact McNemar test on the shots where two decoders disagree.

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

For a repetition code the optimal receiver is therefore a **reliability-weighted vote**: round r votes for its reading with weight log((1 − ε_r)/ε_r), where ε_r is the probability that reading r is wrong given the whole shot. This is also the optimal rule for combining annotators of unequal quality (Nitzan and Paroush, 1982; Dawid and Skene, 1979). The problem left is to estimate ε_r, and the eight individual checks carry the evidence for it.

## 5. Decoders

All three decoders below output one number per shot: the log-odds that the first reading is wrong, e_0 = 1. All are trained on the label with the cross-entropy loss, on the hardware train split only. None uses a simulated shot or a fitted error model.

### 5.1 HMM vote: the textbook receiver

A hidden Markov model with K = 4 hidden modes. In each round the mode sets the probability that the reading is wrong. The transition matrix changes linearly with the round index, which lets the model follow the drift. Each round also emits a coarse summary of its detection events (how many X and Z checks fired), with a mode-dependent distribution. The output is the difference of the two log-likelihoods, for the error sequence q and for its complement.

I train the HMM on the decision, not on the data likelihood. Speech recognition made the same move in the 1980s (Bahl et al., 1986): a generative model with the wrong structure classifies better when its parameters are fitted to the classification. The model has about 150 parameters.

### 5.2 Vote network

A bidirectional GRU (2 layers, hidden size 96) reads the shot round by round. Its input per round is: the 8 detection events, the running value of each X check (the cumulative parity of its detection events), the running parity q_r, the round index, and the rotation angle α of the run. A small head turns the state of each round into one signed number, the vote of that round. The output is the sum of the votes.

The sum is the design choice. It forces the network into the shape of the optimal receiver of Section 4: per-round evidence with a learned, context-dependent weight. The recurrent state only has to estimate how reliable the current round is. It does not have to carry the answer through 100 steps.

The network has 300 000 parameters. The GNN-RNN has 1.6 million.

### 5.3 Two estimators of the same bit

The first reading error e_0 is the XOR of six bits: the first-round error of each X check. There are two ways to estimate it.

**A. Vote of products.** Form the product reading in every round and vote over rounds, as above. A data-qubit error flips two X checks at once, so the product never sees it. The price: the product of six noisy outcomes is far noisier than one outcome.

**B. Product of votes.** Estimate the first-round error of each check from that check's own sequence, then combine the six estimates. One check is much cleaner than the product. The price: data errors change the true value of a single check over time, so only the rounds before the first nearby data error help.

A is right when bursts and data errors dominate. B is right when single-check measurement errors dominate, which is the rotated readout. Matching behaves like B. This explains the pattern in the baselines: the HMM vote, a pure A estimator, matches the GNN-RNN at α = 0 and is twice as bad as matching at α = 0.8.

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
