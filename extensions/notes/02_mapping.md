# The same problem in other fields

I looked for solved problems with the same shape as ours. The shape is: a stream of binary events on a small graph, hidden states that last many steps and change the event statistics, and one bit to infer at the end.

## The core mapping: a repetition code over a channel with memory

In an X-type stability experiment the product of the X checks has a fixed true value. Round r gives a noisy reading s_r of it. The detection events give q_r = s_r ⊕ s_0 for every round. The logical outcome is s_{T−1}, so the decoder only has to decide s_0. That is decoding a **repetition code of length T**.

On the chip the channel is not memoryless. The error rate of a reading drifts from 16 % to 33 % inside a shot and errors come in bursts (note 01). Communication engineers call this a **Gilbert-Elliott channel**: a hidden "good or bad" state that switches slowly, with a different error rate in each state.

Three results from that field carry over directly:

1. **Memory is a resource.** The capacity of a Gilbert-Elliott channel is higher than that of a memoryless channel with the same average error rate (Mushkin and Bar-David, 1989). A decoder that treats errors as independent, as matching does, throws this away.
2. **Estimate the channel state inside the decoder.** The best receivers run a forward-backward pass over the channel state and feed its output to the decoder as per-symbol reliabilities (Eckford, Kschischang and Pasupathy, 2005, for LDPC codes). For a repetition code this is exact and cheap.
3. **A bad symbol is an erasure.** A code of distance d corrects d − 1 erasures but only (d − 1)/2 errors (Forney's generalised minimum distance decoding, 1966). In a vote, a round known to be bad gets weight zero and stops outvoting good rounds.

So the optimal decoder has a simple form: a **reliability-weighted vote**. Each round votes with weight log((1 − ε_r)/ε_r), where ε_r is the probability that this reading is wrong given everything else seen in the shot.

## Other fields that solve a piece of it

| field | their problem | what it gives us |
|---|---|---|
| Crowdsourcing (Dawid and Skene, 1979; Nitzan and Paroush, 1982) | many annotators of unknown quality label one item | the weight log((1 − ε)/ε) is the optimal vote; quality can be learned from agreement alone |
| Switching state-space models, factorial HMMs (Ghahramani and Jordan, 1997) | several hidden chains explain one signal | our old tracker is one; exact inference blows up, so learn the inference with a network |
| Speech: discriminative HMM training (Bahl et al., 1986) | HMM fitted for likelihood is not the best classifier | train the HMM on the decision, not on the data likelihood; this removes the need for a correct noise model |
| Speech: missing-feature recognition (Cooke et al., 2001) | parts of the spectrogram are buried in noise | estimate a reliability mask, then marginalise the masked parts |
| Change-point detection (Page's CUSUM, 1954) | spot the moment a rate changes | the running log-likelihood ratio per check is the right leakage feature |
| Deep unfolding, neural belief propagation (Hershey et al., 2014; Nachmani et al., 2016) | hand-built message passing is suboptimal on loopy models | unroll the algorithm and train its parameters end to end |
| Event cameras | sparse binary events in space-time | raw events are a poor input; an integrated "time surface" works better. Our integrated input is the running parity q_r |
| AlphaQubit (Bausch et al., 2024) | surface-code memory with leakage | one recurrent state per check, soft leakage inputs when the readout provides them |

## What I build from this

Two decoders, one small and one flexible, both trained on the decision (the label), not on a noise model.

1. **HMM vote.** A hidden Markov model with K modes on the reading sequence, with a transition matrix that drifts with the round index and a coarse summary of each round's events as side information. The output is the log-likelihood ratio of the two hypotheses for s_0. About 150 parameters. It is the Gilbert-Elliott receiver, trained discriminatively. It tells us how much of the task is "a bursty channel on one bit".
2. **Vote network.** A bidirectional recurrent network that sees, per round, the detection events of each check, each X check's own running value, and the running parity q_r. It outputs one signed vote per round and the logit is their sum. It is the same receiver with the reliability estimate learned freely from all eight checks. It answers the five weaknesses of note 01: it sees whole bursts in both time directions, keeps check identity, gets the readings as input, never trains on a simulated model, and is told the readout setting.

What I do not build: a better matching graph. Note 01 explains why matching is the bottleneck here.

## Scope, stated early

The vote picture is exact for stability experiments. For a memory experiment the same idea needs a code-aware last step, since the outcome is no longer a product of readings of one bit. That extension is future work and I do not claim it.
