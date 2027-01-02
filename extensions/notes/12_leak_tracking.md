# A decoder that follows leaked qubits

**In short**

- A leaked qubit makes its neighbours answer at random for many rounds. The chip does not report it. Normal decoders get confused.
- I built a decoder that follows the leaked qubits the way a radar follows a faint plane. It keeps many possible stories, each with its probability, and adds them up.
- It learns the noise of the chip from the syndrome alone, and it finds by itself the errors that its noise model is missing. No labels, no leakage readout, no neural network.

Logical error per round on three Google chips:

| chip and code | Google's best shipped decoder | AlphaQubit, published | mine |
|---|---|---|---|
| Willow, d = 7 | 0.171 % | 0.143 % | **0.119 %** |
| Willow, d = 5 | 0.353 % | 0.303 % | **0.282 %** |
| Willow, d = 3 | 0.706 % | 0.650 % | 0.692 %, with labels 0.643 % |
| Sycamore 2022, d = 5 | 2.91 % | 2.75 % | **2.69 %** |
| 72 qubits, d = 5, no leakage removal | 0.721 % | none | **0.472 %** |
| 72 qubits, d = 5, with leakage removal | 0.502 % | none | **0.375 %** |

- On an IBM chip, ibm_berlin, it makes 6.5 % fewer failures than the neural decoder GNN-RNN on the same test shots, both trained with labels. At d = 5 it is 10 %.
- AlphaQubit is Google's neural decoder. It learned from labelled shots of the same chip. Its answers per shot are not public, so I compare with the published numbers.
- It also runs online. With only three rounds of look-ahead it makes 0 to 0.6 % more failures than offline.
- It is too slow for real time on superconducting chips: 0.1 to 0.5 ms per round at d = 5 on one CPU core.

## The problem

A qubit leaks when it leaves its 0 and 1 states and sits in a higher one. It can stay there for 10 or 20 rounds. All that time, every check next to it gives random answers.

A normal decoder does not know this. It sees many detections in one place and explains each of them with a separate error. Often it picks the wrong correction.

The chip does not say which qubit leaked, or when. But the random answers leave a trail in the syndrome.

## The ideas, borrowed from other fields

Every hard part of this problem has been solved before, in another field.

| field | what they do | what I do |
|---|---|---|
| **Radar** | A faint plane is lost in noise. A radar that decides at every sweep will miss it. So it keeps many possible tracks, each with a probability, and lets the next sweeps decide. | I keep many possible stories of errors and leaked qubits. |
| **Speech recognition** | It learns its sound model from recordings, by asking which hidden words were likely. | I learn the noise of the chip from the syndrome, by asking which hidden errors were likely. |
| **Navigation** | A Kalman filter predicts the next measurement. If its model is right, the prediction errors are pure noise. | I check my noise model in the same way and see where it is wrong. |
| **Language models** | They merge the two pieces of text that stand together most often, again and again, until words appear. | I merge the two errors that come together most often. |

The first one is the heart of the decoder. The plane is the leaked qubit, and the syndrome is the noisy echo. Engineers call it multi-hypothesis tracking.

![One simulated shot at d = 5: the detections around one leaked qubit, and the leak probability my decoder gives it](../figures/leaktrack/track.png)

This is one simulated shot that I picked as an example. The shaded rounds are the ones where the qubit is really leaked. The decoder sees only the dots.

## The model

Two things go wrong on the chip.

1. **Ordinary errors.** Each has a probability and flips a fixed set of detectors, and maybe the logical bit. This is the usual error model of Stim.
2. **Leakage.** Every qubit has a hidden state, leaked or not. In each round it leaks with probability b and comes back with probability r. Every qubit has its own b and r. While it is leaked, a random Pauli hits it at every step of the circuit.

This is version 1. Version 2 changes how a leak starts and what a leaked qubit does to its checks. Version 3, the final one, adds errors that the decoder finds itself. Two sections below explain these steps.

NIST showed that leakage with twirled gates is exactly this kind of hidden Markov process ([2611.21928](https://arxiv.org/abs/2611.21928)). They did not build a decoder.

## The decoder

The best decoder adds up the probability of every story that fits the syndrome. It does so once for "the logical bit flipped" and once for "it did not", and picks the larger sum. A story says which errors happened and which qubits were leaked in which rounds.

There are far too many stories. Four steps make the sum possible.

**1. Sweep through time and merge.** I go through the detectors in time order. Two stories that agree on the open detectors, the logical bit and the leaked qubits have the same future. So I merge them and add their probabilities. This merging is not mine. Frontier ([2606.20513](https://arxiv.org/abs/2606.20513)) and Guided Frontier ([2612.15295](https://arxiv.org/abs/2612.15295)) do it for ordinary errors. What I add is the leaked set, so my state is

(parity of the open detectors, logical bit, set of leaked qubits).

A leak and a return are then two more branches, like any error.

**2. Do not guess the random kicks.** A leaked qubit can flip its checks in many patterns, all equally likely. Guessing the pattern would multiply the stories. Instead I run Gaussian elimination once, before decoding. It turns the patterns of one qubit and one round into a few basic kicks, and each basic kick starts at a different detector. When the sweep closes that detector, its measured value tells whether the kick happened. So a leaked qubit costs a factor of about 1/2 per detector and no extra stories.

**3. Keep the stories that have a future.** I keep at most K = 1000 states. To rank them I look ahead. For every open detector: how likely is it that a later error explains it? For every leaked qubit: do the next rounds look more like "still leaked" or "not leaked"? Both guides are cheap estimates. They only decide what to drop. The sum itself uses the true probabilities.

Each logical value keeps its own best states. Otherwise the winner pushes the loser out, and the decoder becomes too sure of itself.

**4. Spend time only where there is doubt.** Every shot gets a quick pass. Only shots with a small log-odds (below 3) get a ten times finer one. Guided Frontier also sends only hard shots to its slow stage.

## Learning without labels

The decoder needs the rates of all errors, and b and r for every qubit. Nobody hands these out for a real chip.

The sweep can record what it kept. Running that record backwards gives, for every shot, the probability that each error happened and each qubit was leaked. Averaged over many shots, these give better rates. Then I repeat. This is the EM algorithm (Baum-Welch in speech).

- It needs the syndrome only. No logical labels, no leakage readout.
- It also finds errors the starting model does not have. I add every pair of simultaneous faults on nearby qubits at a tiny rate and let the data raise the real ones.
- If logical labels exist, the same backward pass gives the gradient of log P(label | syndrome), so I can train on them as well. At d = 5 I tried it with 200 000 labelled shots of the 72-qubit chip. In cross-validation the failures fell by at most 0.6 %, so I left it out. The label-free rates are already good enough there.

Learning error rates from syndromes is not new. Wagner et al. did it in 2021 (Phys. Rev. Research 3, 013292). Takou et al. ([2606.11496](https://arxiv.org/abs/2606.11496)) did it on Willow and on an IBM chip. NVIDIA ([2611.21321](https://arxiv.org/abs/2611.21321)) uses EM with belief propagation. The strongest result is from Cao et al. ([2602.19722](https://arxiv.org/abs/2602.19722)): they fit the likelihood of the syndromes and decode with an exact tensor network. On Willow at d = 5 they make 9 to 11 % fewer errors than the best decoder Google shipped. Riverlane ([2611.06605](https://arxiv.org/abs/2611.06605)) searches for missing error pairs. None of these models has leakage or any hidden state.

## The decoder checks its own model

### The test

A radar tracker has a simple health check. Before every echo it predicts what it will see. If its model is right, the prediction errors are pure noise. If they follow a pattern, the model misses something. Engineers call this a whiteness test.

My decoder can run the same check. The forward sweep gives the probability that a detector fires, given everything before it. I took these prediction errors for 5000 real shots and for 5000 shots drawn from the learned model. Then I looked for pairs of detectors whose errors move together in the real shots only.

One place stood out: qubit (7,5), the one that leaks most. About nine in ten of its leaks started together with an error on its neighbour (7,3).

### First finding: leaks are born inside a gate

The physics explains it. A CZ gate takes the pair from 11 to 20 and back. When the way back fails, one qubit stays leaked and its partner has fallen from 1 to 0 ([2211.04728](https://arxiv.org/abs/2211.04728)). So the leak starts with a flip on the partner. The circuit tells which detectors this flip touches, and every gate has its own pattern.

At d = 5 there are 160 ways to pick a gate and the qubit that leaks in it. For 112 of them the pattern differs from a plain leak. I gave all 112 the same tiny rate and let the learning decide. No labels here either.

![Learned leak rate of every gate on the 72-qubit chip, and the same rates from two separate data sets](../figures/leaktrack/gates.png)

- **Two separate experiments agree.** The X runs and the Z runs give the same rates for the 112 candidates (rank correlation 0.96). If I count only the 34 candidates that rise above 0.001 % per round, it is still 0.84.
- **A third experiment agrees too.** The run with leakage removal finds four of the same six leakiest gates. By chance this happens 3 times in 100 000. The worst gate, (7,5) with (7,4), does not leak there.
- **One gate stands out.** Qubit (7,5) leaks in its gate with (7,4) in 1.6 % of the rounds. This is 80 % of all the gate leaks on the chip.
- **It costs no extra experiment.** The decoder points at the gate that needs a new calibration, from normal error correction runs.

The gates themselves have no known answer to compare with. But one learned number has. For every gate leak the decoder also learns the chance that the leak goes on in the next round, and there the circuit tells what to expect:

| who leaks | what the circuit does | learned chance that the leak goes on |
|---|---|---|
| data qubit, no leakage removal | nothing | 89 to 93 % |
| check qubit | reset in every round | 20 to 22 % |
| data qubit, with leakage removal | cleaned in every round | 2 % |

One gate shows it best. Qubit (4,6) leaks in its gate with (4,7) at almost the same rate in both runs, 0.07 % and 0.09 % per round. Without leakage removal its leaks go on with chance 0.92, with it 0.003.

Nobody told the decoder about the resets. The 20 % of the check qubits comes mostly from one of them, (2,5). The rest are near 4 %. I do not know why (2,5) is different.

### Second finding: a leaked qubit is absent, not random

My first model let a leaked qubit flip each neighbour check with chance 1/2. The prediction errors did not agree. For (7,5), the checks on its left and on its right kept a fixed relation from one round to the next.

A leaked data qubit takes no part in the gates, so its checks lose one member. A shortened check gives a random value in every round. But two checks of the same kind have lost the same member, so their product stays fixed. My first model threw this information away.

There is a second effect. A gate with a leaked partner turns the check qubit by a fixed angle. This flips the check with a fixed chance, different for every gate. The decoder learns these chances too.

- For (7,5) the chance is 0.08 for the check on one side and 0.81 for the check on the other. A coin would give 0.5.
- The X runs and the Z runs agree again: over 36 such chances the correlation is 0.95 and the typical difference 0.06.
- As an angle these chances are 0.2π to 0.7π. Google measured about 0.65π for one kind of leak ([2211.04728](https://arxiv.org/abs/2211.04728)).

That a missing qubit leaves the product of its checks intact is well known from broken qubits and lost atoms. I did not find a decoder that uses it for leaks it has to infer from the syndrome.

### What it brings

| validation shots | version 1 | **version 2** | change |
|---|---|---|---|
| no leakage removal, 60 000 shots | 7443 failures | **7159** | −3.8 % (p = 4e-8) |
| with leakage removal, 50 000 shots | 4939 failures | **4924** | −0.3 % (p = 0.6) |

The same extra learning without the two changes gives only −0.2 %. With leakage removal nothing changes, as expected: hardly any leaks are left to describe.

**The test.** Version 2 was scored once on 500 000 shots per run (`FROZEN_google3.json`). Version 1 had already been scored on these shots. I had used none of them to choose anything.

| | Google, best of five | version 1 | **version 2** | version 2 against version 1 | against Google |
|---|---|---|---|---|---|
| no leakage removal | 76 096 failures | 57 464 | **54 895** | -4.5 % (p = 5e-70) | -27.9 % |
| with leakage removal | 57 039 failures | 45 301 | **45 132** | -0.4 % (p = 0.03) | -20.9 % |

Online, version 2 makes 55 153 and 45 154 failures, 0.5 % and 0.05 % more than offline.

## The decoder finds the errors it is missing

The gate leaks came from physics I could look up. The rest of the gap had no name. Real shots still failed 25 to 50 % more often than shots drawn from my model. So I let the decoder look for the missing errors itself.

### The idea comes from language models

Nobody gives a language model a list of words. It starts from single letters. It merges the two pieces that stand together most often, counts again, and merges again. This is called byte-pair encoding. It finds common syllables and words on its own.

My decoder does the same with errors.

1. **Draw whole stories.** After a sweep I walk its record backwards and draw a few complete error stories for every shot. A likely story is drawn often, an unlikely one rarely.
2. **Count.** In these stories I count which two errors come together more often than chance allows.
3. **Merge.** Every pair far above chance (3 standard deviations) becomes one new kind of error with its own rate.
4. **Learn again.** EM sets all the rates again. Then I can repeat. A pair can merge with a third error, so larger groups can grow.

It needs no labels and no list of suspects. The only limit: the two errors are at most 3.7 sites and one round apart.

Riverlane ([2611.06605](https://arxiv.org/abs/2611.06605)) also adds pairs of errors, so the goal is not new. They pick the pairs from detector correlations and choose the cut-offs by the logical error rate, on separate data. On the real chip they then set all the weights again from pair correlations. I count inside complete error stories, use no labels, learn every rate again with EM and can repeat.

### What it found

**On the 72-qubit chip** it found about 1200 new kinds of error in each run. Each one is rare. Together they happen 3.4 times per 100 rounds with leakage removal and 2.1 times without it. The X runs and the Z runs learn their rates separately, and the rates agree (rank correlation 0.82 and 0.67).

![Left: the pairs of data qubits that swap and the data qubits that leak for one round. Right: the two kinds of error of a swap are equally frequent](../figures/leaktrack/groups.png)

- **Qubits that swap.** Some pairs of data qubits make two kinds of double error, and both kinds are equally frequent. Two qubits that exchange their states do exactly this. The strongest pair, (4,6) with (4,8), does it in 1.1 % of the rounds, although no gate connects the two. This is my reading of the numbers. I have no direct proof.
- **It completes half swaps.** My first pair search had found the strong swaps. In 7 cases it had only one of the two kinds. The new search knows nothing about swaps, and it found the other kind in 6 of the 7. Any other double error of the same qubits came up in 8 of 43 cases (p = 0.001).
- **Leaks that live for one round.** I ran the search a second time and it found larger groups. The clearest ones flip all four checks around one data qubit in the same round. A leak does this when the hardware cleans it at the end of the round. The control fits: on the run without leakage removal, where leaks live long, the same search finds no clear group of this kind (z = 3.8 at most, against 25).

**On Willow** the most frequent new error is a different one: two neighbouring check qubits answer wrong in the same round.

![Left: the check qubits of Willow that fail together. Right: the same two qubits, learned from two different codes, give similar rates](../figures/leaktrack/stray.png)

- **Almost every neighbour pair does it.** At d = 7 the search found it for 66 of the 72 pairs of diagonal neighbours. By chance, both would be wrong in 0.5 % of the rounds. This error adds another 1.4 %.
- **It is not a leak.** A leaked data qubit would disturb all four checks around it, so also the pairs that are two sites apart. Those pairs show it 9 times less.
- **The same qubits, learned twice.** Google also ran four smaller codes (d = 5) on the same part of the chip. Each code learned its own noise from its own runs. The rates of the same two qubits agree between the large and the small codes: rank correlation 0.83 over 128 pairs (p = 3e-34). Both sizes find 98 of them. The 23 that only one of them finds are weak. So this belongs to the qubits and not to one fit.
- **Google names it.** In its error budget for Willow ([2408.13687](https://arxiv.org/abs/2408.13687)), Google lists stray interactions between neighbouring qubits while the CZ gates run. It says that they cause two kinds of correlated error, ZZ and swap-like. A ZZ error on two check qubits makes both answer wrong. So the decoder found both kinds from the syndrome alone: swaps on the 72-qubit chip and ZZ on Willow.

I have no direct proof of the cause. Crosstalk in the readout would look exactly the same in the syndrome. And on the 72-qubit chip, where the same error also shows up, the two runs do not agree on which pairs are the worst (rank correlation 0.07).

### The wiring of the chip shows up

Neighbours are not the whole story. Arms et al. ([2512.10814](https://arxiv.org/abs/2512.10814)) saw that on Willow at d = 7 check qubits far apart also answer wrong together, almost only along one diagonal of the chip. They suspect the readout, but they had no details of the wiring. I repeated the test in a simpler way and took it to the other chips. I ask one question for every pair of check qubits more than 4 sites apart: do they fire in the same round more often than four rounds apart? This needs no model and no labels, only the raw detections.

![Left: the check qubits of Willow far apart that fire together too often. Right: the effect along the two diagonals in eight data sets](../figures/leaktrack/wiring.png)

- **The pairs lie on one diagonal.** On Willow at d = 7, 44 of the 62 far pairs on the same diagonal do it (more than 3 standard errors). On the other diagonal only 3 of 62 do. The effect reaches from one end of the code to the other, 8.5 sites. This confirms Arms et al.
- **The direction is the same everywhere.** The four d = 5 codes of Willow, both runs of the 72-qubit chip and the older Sycamore chip all show it on the same diagonal.
- **The readout lines run this way.** Several qubits share one readout line. Google writes that on a 72-qubit Sycamore chip the lines run diagonally, with 6 qubits on each ([2308.02079](https://arxiv.org/abs/2308.02079), supplement). For Willow I found no such sentence. But the public device file in [Cirq](https://github.com/quantumlib/Cirq) shows 15 diagonals with exactly 7 qubits each in this direction (15 × 7 = 105). In the other direction the diagonals have 4, 7 or 8.

So the likely cause is crosstalk between qubits on one readout line, and the syndrome alone shows how the chip is wired. The effect is weak. On Willow, two checks 4.2 sites apart fire together about 600 times in 100 000 rounds by chance, and 9 more times because of this. On the 72-qubit chip it is 23 more times, on Sycamore 46.

This also helps with the neighbours. If the readout line were their main cause, the neighbours on one line would be much worse than the neighbours across. They are only a little worse: 0.022 % against 0.017 % per round. So most of the neighbour errors must come from something else, and the ZZ coupling that Google names fits.

### Does it explain the chip?

About half of the gap closes. This is how much more often the chip fails than my model predicts, with leakage removal:

| rounds, basis | without the found errors | with them |
|---|---|---|
| 10, X | 48 % | 34 % |
| 10, Z | 34 % | 26 % |
| 20, X | 33 % | 16 % |
| 20, Z | 24 % | 12 % |

Each number has an error of 4 to 8 points.

### What it brings

| validation shots | without the found errors | with them | change |
|---|---|---|---|
| 72 qubits, with leakage removal, 50 000 shots | 4924 failures | **4777** | −3.0 % (p = 2e-5) |
| 72 qubits, without, 60 000 shots | 7159 | **7017** | −2.0 % (p = 5e-4) |
| Willow d = 7, 30 000 shots | 1094 | **973** | −11 % (p = 3e-7) |
| Willow d = 5, 120 000 shots | 9338 | **8856** | −5.2 % (p = 2e-21) |

The larger groups from the second search are rare. They changed nothing in the failures: 4786 against 4777 on the 72-qubit chip, 952 against 949 on Willow at d = 7. So I kept one search.

The tests agree: 3.5 % fewer failures on the 72-qubit chip (p = 3e-12) and 3.6 % fewer on Willow at d = 5 (p = 2e-68). They are in the results.

## Some errors follow a clock

So far every error has one fixed rate. On the 72-qubit chip with leakage removal this is not true for the swaps.

I went back to the raw detections. For each swap I counted how often it happens in round 1, in round 2, and so on. The rate goes up and down like a sine.

![How often two pairs of qubits swap, in every round](../figures/leaktrack/clock.png)

- **The strongest swap, (4,6) with (4,8), goes from 0.1 % to 2.3 % and back every 3.1 rounds.** The next one, (5,7) with (5,9), needs 16 rounds.
- **The clock starts with the shot.** Runs of 5, 10, 20 or 50 rounds have the same rate in the same round. After 50 rounds the sine is still sharp.
- **X and Z runs agree.** They are separate experiments, and both give a period of 3.102 ± 0.001 rounds.
- **Smaller codes on the same qubits show it too.** The rate and the depth of the sine stay the same. The period changes from code to code, but never between the X and Z runs of one code.
- **Each pair shows one kind of swap.** A swap makes two double errors, and there are two kinds: XX with YY, or XY with YX. In the three clearest pairs the second kind is 30 to 60 times weaker than the first. The two errors of the strong kind come equally often, and their rate falls to almost zero once per period.

| swap | code | rate per round | depth of the sine | period in rounds, X runs | Z runs |
|---|---|---|---|---|---|
| (4,6) with (4,8) | d = 5 | 1.2 % | 0.9 | 3.102 ± 0.001 | 3.102 ± 0.001 |
| | d = 3 at (5,7) | 1.3 % | 0.9 | 2.515 ± 0.001 | 2.514 ± 0.001 |
| (5,7) with (5,9) | d = 5 | 1.1 % | 0.9 | 16.03 ± 0.05 | 16.04 ± 0.05 |
| | d = 3 at (5,7) | 1.0 % | 0.9 | 12.99 ± 0.04 | 12.99 ± 0.04 |
| (5,5) with (7,5) | d = 5 | 0.2 % | 0.5 | 2.18 ± 0.01 | 2.17 ± 0.01 |
| | d = 3 at (5,5) | 0.2 % | 0.5 | 3.25 ± 0.01 | 3.22 ± 0.01 |
| | d = 3 at (7,5) | 0.2 % | 0.5 | 8.42 ± 0.10 | 8.41 ± 0.09 |
| (7,3) with (7,5) | d = 5 | 0.2 % | 0.5 | 2.55 ± 0.01 | 2.54 ± 0.01 |
| | d = 3 at (7,5) | 0.2 % | 0.5 | 6.09 ± 0.06 | 6.10 ± 0.06 |

**My reading.** Two musical notes that are almost the same give a beat: loud, quiet, loud. Two qubits do the same. Their frequencies differ a little, so the phase between them turns by the same angle in every round. When the phase is right, a weak stray coupling swaps them. When it is wrong, nothing happens. The strength of the coupling belongs to the chip, so it is the same in every code. The frequencies move a little from one experiment to the next, so the period changes.

One detail needs more. A phase that turns freely would show both kinds of swap, taking turns. The chip shows one. The data qubits also get echo pulses while the check qubits are read out ([2408.13687](https://arxiv.org/abs/2408.13687), figure S12). I put regular echo pulses in a toy model of two qubits (`swaptoy.py`):

- If the spacing of the pulses fits the frequency difference, the small kicks of one round add up. Only one kind of swap survives, its two errors are equal, and the rate falls to zero once per period. This is what the chip shows.
- If it does not fit, almost nothing happens. This would explain why only a few pairs swap.

If this is right, the period measures the frequency difference of the two qubits, up to a multiple of half the round rate. It costs no extra experiment. And a small change in the spacing of the pulses should remove the swap. I cannot test that from the outside.

**Not only the swaps.** For every pair of nearby detectors I asked: is the rate the same in every round, apart from a slow trend? This uses only raw detections, no model.

| chip, runs | pairs where the rate is not flat, in X and in Z |
|---|---|
| 72-qubit chip with leakage removal, 50 rounds | **38 of 198** |
| 72-qubit chip without leakage removal, 50 rounds | 1 of 198 |
| Willow, d = 7, 50 rounds | 0 of 518 |
| Sycamore, 25 rounds | 0 of 198 |

Every row has 25 000 shots per basis, and "not flat" means p < 1e-6. With all ten run lengths together the first row becomes 64 of 198. The pattern is fixed: one half of the runs repeats the pattern of the other half (median correlation 0.86). Errors of a single qubit do it too. A Y error on qubit (6,6) swings between about 0.4 and 1.5 % per round. Its curve has several periods at once, so the simple beat does not explain it fully.

So the noise has a clock in the runs with leakage removal, and almost none in the runs without it. That step is the natural suspect. I cannot check it from the outside.

**Does it help the decoder?** Yes, a little. I gave the clock to the decoder: the rate of each swap now depends on the round. Settings fixed in `FROZEN_clock.json` and committed before the test, scored once, 500 000 shots per row.

| 72-qubit chip with leakage removal | failures without the clock | with the clock | change | 95 % interval | p |
|---|---|---|---|---|---|
| d = 3 code at (5,7), shots no version had seen | 102 735 | 102 246 | -0.48 % | -0.68 to -0.27 % | 5e-6 |
| d = 5, shots that earlier versions were scored on | 43 863 | 43 332 | **-1.21 %** | -1.59 to -0.83 % | 3e-10 |

The gain is small because only a few pairs swap. But it is real, and it shows that the clock is not an artifact of how I counted.

I found no earlier report of error rates that oscillate with the round number, in several searches. Spitz et al. (2018) and others follow a slow drift of the noise. Takou and Brown ([2510.23797](https://arxiv.org/abs/2510.23797)) estimate coherent errors from the syndrome in simulation, with rates that do not depend on the round.

## Checks

- **Exact on small circuits.** At d = 3 with 3 and 4 rounds I let two or three qubits leak. I listed every possible leak history (64 to 512) and computed each one with a separate method. In all 13 cases the log-odds of the decoder agreed to 2·10⁻⁴. Without leak tracking they were off by up to 5.9.
- **It finds known leak rates.** I simulated chips where every data qubit has its own leak rate and leak time, and learned both from the syndrome. The learned log-rates correlate 0.998 (d = 3) and 0.981 (d = 5) with the true ones. The learned decoder makes as many errors as one that knows the truth.

  | simulated chip, 4000 new shots | failures |
  |---|---|
  | d = 3: no leak tracking / learned / true rates | 255 / 196 / 203 |
  | d = 5: no leak tracking / learned / true rates | 63 / 35 / 37 |

  ![True and learned leak rates and leak times](../figures/leaktrack/rates.png)

  The learned leak rates are 10 to 40 % too low. The reason is the pruning: leaks with a weak trace get dropped before they are counted. On shots drawn from the learned model the sweep finds only 76 to 84 % of the leaks. I tried a correction: run the same sweep on model shots and move the rates until both give equal counts. The rates went up by 40 %. The number of failures did not change. So the bias is real but harmless, and I kept the simple version. The final version shows the same: from its own shots it learns 26 % too few new leaks per round, and 11 % too few with a beam that cuts 30 times later.
- **No label leaks in.** On Google's 72-qubit runs, 50 000 shots come from only 10 initial bit strings. Raw measured bits could give the string away, and with it the label. So the decoder sees detection events only, the same input as Google's decoders.

## Results

I chose everything on separate shots, wrote the settings down and committed them. Then I scored each test once.

The decoder grew while I tested it. So three versions appear below.

| version | what it can do | tested on |
|---|---|---|
| 1 | follows leaks, learns all rates without labels | 72 qubits, Sycamore, Willow d = 5, simulation, ibm_boston |
| 2 | + leaks born in gates, a leaked qubit is absent | 72 qubits |
| **3, final** | + errors it found itself | 72 qubits, Willow d = 7, d = 5 and d = 3 |

Willow removes its leaks in hardware, so there I added the found errors straight to version 1.

### Google's 72-qubit chip, d = 5

This is the main test. Google published many runs of the same code and the output of five decoders for each. I used two sets of runs. In one the chip has no hardware step that removes leakage. In the other it has. The circuit files show which is which: sample_07 has five extra qubits and, in every round, one more reset next to every data qubit. This is Google's leakage removal step ([2408.13687](https://arxiv.org/abs/2408.13687)). sample_11 has none of it.

Each set has 200 000 test shots: both bases, 5 to 50 rounds. My decoder got detection events only and no labels.

| | no leakage removal | | with leakage removal | |
|---|---|---|---|---|
| decoder | failures | error per round | failures | error per round |
| Google, best of five | 30 586 | 0.733 % | 22 923 | 0.504 % |
| mine, without leak tracking | 27 226 | 0.643 % | 18 165 | 0.377 % |
| **mine, with leak tracking** | **23 201** | **0.521 %** | **18 232** | **0.377 %** |

![Failure probability against rounds on the 72-qubit chip](../figures/leaktrack/g72.png)

- **Without leakage removal: 24 % fewer failures** than Google's best (95 % interval 23 to 25 %). Leak tracking alone gives 15 %. The rest comes from the near-optimal sum and the learned noise.
- **With leakage removal: 20 % fewer.** Leak tracking adds nothing here. There is little left to track, and it does no harm either (+0.4 %, p = 0.17).
- **Software against hardware.** Google's best decoder makes 22 923 failures when the hardware removes leakage. Mine makes 23 201 when it does not. So following the leaks in software helps about as much as removing them. These are two different experiments, so take it as a rough comparison.

Google's own neural decoder is not in these files. I cannot compare with it on these shots.

**The same test again, on fresh shots.** I took 300 000 more shots per set that no version of my decoder had seen. I kept the learned models, froze the settings, added the online version (it sees three rounds ahead) and scored once.

| | no leakage removal | | with leakage removal | |
|---|---|---|---|---|
| decoder | failures | error per round | failures | error per round |
| Google, best of five | 45 510 | 0.721 % | 34 116 | 0.502 % |
| mine, without leak tracking | 40 113 | 0.629 % | 27 157 | 0.377 % |
| **mine, with leak tracking** | **34 263** | **0.510 %** | **27 069** | **0.375 %** |
| **mine, with leak tracking, online** | **34 381** | **0.512 %** | **27 105** | **0.375 %** |

- The first result holds: 24.7 % fewer failures without leakage removal (interval 24.1 to 25.4 %) and 20.7 % with it (19.9 to 21.4 %).
- Going online costs 0.3 % more failures without leakage removal (p = 0.03) and 0.1 % with it (p = 0.14).

**The final version, on files that no version had seen.** The run with leakage removal has two more files, with 7 and 19 rounds. I kept them for the end: 200 000 shots.

| decoder | failures |
|---|---|
| Google, best of five | 11 386 |
| mine, version 1 without leak tracking | 9126 |
| mine, version 1 | 9149 |
| mine, version 2 | 9100 |
| **mine, final** | **8779** |
| **mine, final, online** | **8765** |

- **22.9 % fewer failures** than Google's best decoder (95 % interval 21.6 to 24.2 %).
- **The found errors alone bring 3.5 %** (2.5 to 4.5 %, p = 3e-12).
- **Online costs nothing** here (p = 0.28).

**The final version without leakage removal.** All shots of this run had been used to score earlier versions, but not to choose anything. The final version was frozen first and then scored once, on 300 000 shots.

| decoder | failures | error per round |
|---|---|---|
| Google, best of five | 45 510 | 0.721 % |
| mine, version 1 without leak tracking | 40 113 | 0.629 % |
| mine, version 1 | 34 263 | 0.510 % |
| mine, version 2 | 32 789 | 0.483 % |
| **mine, final** | **32 111** | **0.472 %** |

- **29.4 % fewer failures** than Google's best decoder (95 % interval 28.8 to 30.1 %).
- **The found errors alone bring 2.1 %** (p = 1e-14). All steps after version 1 together bring 6.3 %.

### Google's older chip, Sycamore 2022

Google DeepMind introduced its neural decoder AlphaQubit on this data ([2310.05900](https://arxiv.org/abs/2310.05900)). It has one d = 5 patch, both bases, 13 round counts from 1 to 25, and 1.3 million shots. I kept the published rule: learn on one half of the shots, decode the other half, then swap. The settings came from the 72-qubit chip and I tuned nothing here. I scored this test once.

| decoder | failures | error per round |
|---|---|---|
| Google, belief matching | 309 995 | 3.06 % |
| Google, tensor network | 300 011 | 2.91 % |
| AlphaQubit, published | not given per shot | 2.75 % |
| mine, without leak tracking | 288 292 | 2.71 % |
| **mine, with leak tracking** | **287 368** | **2.69 %** |

![Error per round on Sycamore at d = 5](../figures/leaktrack/syc.png)

- **Against the tensor network, on the same shots:** 4.2 % fewer failures. The error per round is 7.6 % lower.
- **Against AlphaQubit:** 2.692 % (95 % interval 2.673 to 2.711) against 2.748 ± 0.015 %. Their answers for each shot are not public, so I can only compare with the published number. The two scales agree: my rule gives 2.914 % for the tensor network, and Google published 2.915 %.
- **What each one needs.** AlphaQubit trained on two billion simulated shots, then on labelled shots of the chip, and averages 20 networks. My decoder learned each model from fewer than 100 000 shots without labels, in about one hour on one CPU core.
- **Leak tracking is not the reason here.** It gives only 0.3 % fewer failures (p = 2e-6). The gain comes from the learned noise, the pairs of errors and the near-optimal sum.
- **Other neural decoders on this data** report 3.03 % ([2510.22724](https://arxiv.org/abs/2510.22724)), 3.00 % ([2605.17156](https://arxiv.org/abs/2605.17156)) and about the level of the tensor network ([2612.33981](https://arxiv.org/abs/2612.33981)). I found no published number below 2.748 %.

The learned models also show when tracking pays:

| experiment | leaked qubits at any time, learned | gain from tracking alone |
|---|---|---|
| 72 qubits, with leakage removal | 0.01 | none |
| Sycamore 2022 | 0.12 | 0.3 % |
| 72 qubits, without leakage removal | 0.39 | 15 % |

The noise and the number of rounds differ too, so this is only a rough picture.

### Google's newest chip, Willow

Willow is the chip where Google showed that a bigger code makes fewer errors ([2408.13687](https://arxiv.org/abs/2408.13687)). It removes leakage in every round. The data has 50 000 shots for every run, from 1 to 250 rounds.

I learned the noise from the first 20 000 shots, without labels. I chose the settings on the next 5000. The test shots come after these, and I scored them once. I compute the error per round like Google does: one line through the logical fidelity of all runs from 10 to 250 rounds.

![Error per round on Willow at d = 5 and d = 7](../figures/leaktrack/wil.png)

**The final version, d = 7.** 190 000 test shots.

| decoder | failures | error per round |
|---|---|---|
| Google, correlated matching | 31 868 | 0.210 % |
| Google, Harmony | 30 729 | 0.205 % |
| Google, Libra (its best shipped decoder) | 27 302 | 0.171 % |
| AlphaQubit, published | not given per shot | 0.143 % |
| **mine** | **20 521** | **0.119 %** |
| **mine, online** | **20 643** | **0.119 %** |

- **Against Libra, on the same shots: 25 % fewer failures.** The error per round is 31 % lower (95 % interval 29 to 32 %).
- **Against AlphaQubit:** 0.119 % (95 % interval 0.116 to 0.121) against 0.143 ± 0.003 %, so 17 % lower. Its answers for these shots are not public, so I can only compare with the published number. The two scales agree: Libra gives 0.171 % on my test shots, and Google published 0.171 %.
- **What each one needs.** For d = 7 AlphaQubit trained on about 4 billion simulated shots, then on labelled shots of the chip. My decoder learned each basis from 60 000 shots without labels, in about one hour on a CPU.
- **Against the closest method without labels.** Cao et al. ([2602.19722](https://arxiv.org/abs/2602.19722)) learn the noise from the syndrome and decode with Tesseract. They report 0.175 % for X and 0.144 % for Z. Mine makes 0.129 and 0.109 %, so about 25 % less. They use all 50 000 shots of every run, also the ones I learned from, so the shots are not the same.
- **Online costs almost nothing.** The online version sees only three rounds ahead. It makes 20 643 failures against 20 521 offline, 0.6 % more. Its error per round is 0.1195 % (0.117 to 0.122) against 0.1187 %. Same shots, scored once.
- I found no published number below 0.143 %.

**The final version, d = 5.** All four d = 5 codes, 10 to 250 rounds, 760 000 shots. I froze the models and scored them once.

| decoder | failures | error per round |
|---|---|---|
| Google, correlated matching | 195 930 | 0.406 % |
| Google, Harmony | 189 428 | 0.386 % |
| Google, Libra | 180 782 | 0.353 % |
| AlphaQubit, published | not given per shot | 0.303 % |
| **mine** | **156 952** | **0.282 %** |

- **Against Libra, on the same shots: 13 % fewer failures.** The error per round is 20 % lower (95 % interval 19 to 21 %). The two numbers differ because in the longest runs more than a third of the shots fail with every decoder.
- **Against AlphaQubit:** 0.282 % (95 % interval 0.279 to 0.284) against 0.303 ± 0.003 %, so 7 % lower. X runs 0.305 against 0.330 %, Z runs 0.258 against 0.276 %.
- **Against the closest method without labels.** Cao et al. decode d = 5 exactly, with the noise they learned. They make 9 % fewer failures than Libra at 10 rounds and 11 % fewer at 30. I make 18 % and 23 % fewer. Their sum is exact, so the difference must come from the noise model: the leaks and the found errors.
- **What the found errors bring.** Up to 110 rounds I have my first version on the same 480 000 shots. It made 70 427 failures, the final one makes 67 876 (3.6 % fewer, p = 2e-68).
- **Not every shot was fresh.** Up to 110 rounds my first version had already been scored on these shots. In the longer runs no version had touched them.
- **The gain grows with the code.** From d = 5 to d = 7 my error per round falls by a factor of 2.37. For Libra it is 2.06, for AlphaQubit 2.12.

**The first version, d = 5.** This was my first test on Willow: the four d = 5 patches, 1.2 million shots, 10 to 110 rounds. The model had learned from the runs with 10 and 30 rounds.

| decoder | failures | error per round |
|---|---|---|
| Google, correlated matching | 220 631 | 0.418 % |
| Google, Harmony | 208 735 | 0.390 % |
| Google, Libra | 199 469 | 0.365 % |
| mine, version 1 without leak tracking | 176 089 | 0.310 % |
| **mine, version 1** | **175 137** | **0.308 %** |

- **Against Libra: 12.2 % fewer failures** (95 % interval 11.9 to 12.5 %). The error per round is 15.5 % lower.
- **Leak tracking alone gives 0.5 %** (p = 9e-12). The chip already removes most leaks. The gain comes from the learned noise and the near-complete sum.
- These rates come from 10 to 110 rounds only, so do not compare them with the table above or with AlphaQubit.

**The small code, d = 3.** All nine patches, 1 710 000 test shots that no version had seen. At d = 3 I made two versions. One learns without labels, as everywhere else. The other gets a last learning stage with labels, from the first 20 000 shots of every run. AlphaQubit learns from labels too. I fixed both in `FROZEN_wil3.json` and scored each one once.

| decoder | failures | error per round |
|---|---|---|
| Google, Libra | 567 585 | 0.706 % |
| AlphaQubit, published | not given per shot | 0.650 ± 0.006 % |
| mine, without labels | 560 940 | 0.692 % |
| **mine, with labels** | **545 045** | **0.643 %** |

- **Without labels** my error per round is 2 % lower than Libra's (95 % interval 1 to 3 %), but 6 % higher than AlphaQubit's. This is the one code where AlphaQubit wins against my version without labels.
- **With labels** it is 9 % lower than Libra's (8 to 10 %) and equal to AlphaQubit within the errors. Libra gives 0.706 % on my shots and 0.712 % in Google's table, so my shots are slightly easier.
- **Why labels help here and not at d = 5.** Two errors can light up the same detectors and differ only in the logical bit. The syndrome cannot tell how likely each one is, only labels can. My reading, not checked: in a code this small, two single errors can already make such a case.

### An IBM chip, ibm_boston

The first version, on public data of a 2026 paper ([2610.11658](https://arxiv.org/abs/2610.11658)): 25 patches at d = 3 and 9 at d = 5, 4 to 30 rounds. I learned on one half of the shots, without labels, and scored the other half once (`FROZEN_boston.json`). The noise here is much higher than on Google's chips, so I give the share of failed shots.

| | shots | published, belief matching | mine without leak tracking | **mine, version 1** |
|---|---|---|---|---|
| d = 3 | 1 433 600 | 23.5 % | 21.3 % | **20.6 %** |
| d = 5 | 516 096 | 29.1 % | 27.1 % | **26.8 %** |

- **Leak tracking alone** makes 3.5 % fewer failures at d = 3 (95 % interval 2.5 to 4.8 %) and 1.2 % fewer at d = 5 (0.7 to 1.8 %), on the same shots. It helps in 45 of 50 runs at d = 3 and in 15 of 18 at d = 5.
- **Against belief matching:** 12 % and 8 % fewer. The published counts use all the shots of each setting, mine use the second half, so this is not a comparison shot by shot.
- On average over all patches, d = 5 fails more often than d = 3, for all three decoders. At this noise the bigger code does not help.

### A second IBM chip, ibm_berlin, against a neural decoder

This is the chip of Lange et al., with their neural decoder GNN-RNN. It is the only chip here where a neural decoder and mine meet on the same test shots. Two codes at d = 3 and one at d = 5, 5 to 50 rounds, 15 runs, about 10,000 test shots in each. The chip leaks a lot and has no leakage removal.

I used their split. I learned on the training shots, chose everything on the validation shots and froze it (`FROZEN_berlin.json`). Then I scored the test shots once. Failures:

| | d = 3, q36 | d = 3, q85 | d = 5, q85 | all |
|---|---|---|---|---|
| shots | 50 003 | 50 008 | 50 000 | 150 011 |
| belief matching | 12 039 | 11 579 | 15 668 | 39 286 |
| GNN-RNN, trained on labels | 11 391 | 10 290 | 15 017 | 36 698 |
| mine, version 1, no labels | 11 717 | 10 609 | 14 210 | 36 536 |
| mine, final, no labels | 11 690 | 10 298 | 13 674 | 35 662 |
| **mine, final, with labels** | **11 074** | **9 736** | **13 489** | **34 299** |
| the same without leak tracking | 11 052 | 9 755 | 13 549 | 34 356 |

- **With labels, as GNN-RNN has them:** 6.5 % fewer failures (95 % interval 5.6 to 7.4 %). At d = 5 it is 10.2 % (8.7 to 11.6 %), at d = 3 it is 4.0 % (2.9 to 5.1 %).
- **Without any label:** 2.8 % fewer (1.9 to 3.7 %). At d = 5 it is 8.9 % fewer (7.5 to 10.4 %). At d = 3 it loses: 1.4 % more failures (0.2 to 2.6 %).
- **Leak tracking brings nothing here once labels are used:** 0.2 % fewer failures, interval -0.5 to 0.8 %. I gave the version without it the same found errors and the same label stage. So the gain over GNN-RNN comes from the near-complete sum, the found errors and the learned rates.
- **Found errors help:** 2.4 % fewer failures than version 1 (1.7 to 3.1 %), shot by shot. Among them are errors that light up the same check two rounds apart. That fits a chip that does not reset its check qubits.
- **My older UML decoder is equal** at d = 3: 20 796 failures against 20 810. I have no answers per shot for it at d = 5, only the total, 13 447.
- **The comparison is shot by shot.** I ran the authors' published models again on the test shots. The total is 36 698 failures, the published total is 36 688. First I had only the published totals. The intervals above come from the later, paired comparison; nothing in my decoder changed.
- **Were the shots fresh?** The leak decoder had never decoded them. My older decoders had been scored on them, and I knew those results and the ones of GNN-RNN.

The same neural decoder also has published numbers on Willow, for the Z runs only and on other shots. Error per round, GNN-RNN and mine without labels: 0.628 and 0.631 % at d = 3, 0.328 and 0.258 % at d = 5, 0.178 and 0.109 % at d = 7. The distance decides: equal at d = 3, 39 % lower at d = 7 (`willow_gnnrnn.json`).

### The stability runs of ibm_berlin

A stability run asks a different question from a memory run. The code has no logical qubit to protect. The product of the six X checks is known in advance, and the decoder must find it from noisy readings. More rounds make it easier. It is a d = 3 patch, 17 runs: five plain ones of 5 to 100 rounds, and twelve where a rotation error of angle α is added on purpose.

Same rules as above. I learned on the training shots, chose everything on validation and froze it (`FROZEN_stability.json`). Then I scored the 110 007 test shots once. Failures:

| | plain, 5 runs | with rotation, 12 runs | all |
|---|---|---|---|
| GNN-RNN | 2 511 | 6 211 | 8 722 |
| VoteNet + StreamNet, my networks | **2 185** | 5 125 | **7 310** |
| leak decoder, version 1, no labels | 3 361 | 5 967 | 9 328 |
| leak decoder, with labels | 2 419 | **5 053** | 7 472 |
| the same without leak tracking | 2 457 | 5 066 | 7 523 |

- **Against GNN-RNN:** 14.3 % fewer failures (95 % interval 12.7 to 15.9 %). Most of it comes from the runs with rotation, 18.6 %. On the plain runs it is 3.7 % (0.7 to 6.6 %).
- **Against my own networks it loses:** 2.2 % more failures than VoteNet + StreamNet (0.5 to 4.1 %). On the plain runs the loss is 10.7 %. On the runs with rotation there is no clear difference, 1.4 % fewer (-0.7 to 3.5 %).
- **Leak tracking brings nothing here:** 0.7 % fewer failures, interval -0.4 to 1.7 %. It explains the detections better, but it almost never changes the answer. The memory runs of the same chip say the same.
- **Without labels it loses to GNN-RNN:** 6.9 % more failures (4.9 to 9.2 %). This is version 1, without the found errors. On these runs the learned rates need the labels.
- **The noise grows with the round number,** so the rates here change over blocks of rounds. I use one noise model for the plain runs and one per angle.
- **Tried on validation, no gain:** found error pairs, a noise level that differs from shot to shot, longer training. The failures that remain sit in few, noisy shots.
- **Were the shots fresh?** The leak decoder had never decoded them. My other decoders had been scored on them, and I knew those results.

### Simulation

27 test sets: d = 3, 5, 7, rounds 10, 20, 50, and a leak probability per qubit and round of 0, 0.001 and 0.002. A leaked qubit comes back after 10 rounds on average. The decoder used the same assumed rates everywhere (0.001 and 10 rounds). Learning was off.

I scored these sets twice. The first time was with my first version. Its search was too small for d = 7. I then improved the search on other shots, froze it, and scored the sets again. Both results are here.

Failures at 20 rounds and leak probability 0.002:

| d (shots) | belief matching | my older LeakFlag + belief matching | belief matching that is told the leaked qubits | mine, no leak tracking | mine, first version | **mine, final** |
|---|---|---|---|---|---|---|
| 3 (20 000) | 2366 | 1915 | 1544 | 1979 | 1421 | **1408** |
| 5 (10 000) | 997 | 640 | 483 | 836 | 411 | **337** |
| 7 (4 000) | 372 | 153 | 117 | 288 | 156 | **87** |

![Failures in simulation, leak probability 0.002](../figures/leaktrack/sim.png)

- **With leakage (18 sets):** 34 to 84 % fewer failures than belief matching. The first version gave 33 to 72 %.
- **Against belief matching that is told which qubits are leaked:** fewer failures in all 16 sets where I have it. The first version won 13 of 16.
- **Against LeakFlag,** a neural network that I trained for this job: fewer in all 18 sets.
- **The gain grows with the distance.** At d = 7 and leak probability 0.002 it makes a quarter of belief matching's failures at 10 and 20 rounds, and a third at 50.
- **Without leakage (9 sets)** it matches the decoder without tracking in 8 of 9 sets. At d = 3 and 50 rounds it is 3 % worse, because it assumes leaks that are not there.

### Where does the gain come from?

Two things could make my decoder better: the noise model it learned, or the way it adds up the stories. So I mixed them. Google ships the noise models that it tuned on labels. I put them into my sum, and I put my own learned noise into correlated matching. These are validation shots (20 000 to 24 999 of every run), not a test.

| decoder | noise model | 72 qubits, leakage removal | 72 qubits, no removal | Willow, d = 5 | Willow, d = 7 |
|---|---|---|---|---|---|
| Google's best (Harmony, on Willow Libra) | Google's | 6242 | 8388 | 10 844 | 1263 |
| correlated matching | Google's | 7282 | 8983 | 12 855 | 1633 |
| correlated matching | mine | 9230 | 10 393 | 15 293 | 1943 |
| my sum | Google's | 5536 | 7745 | 10 316 | 1136 |
| my sum | mine, without the found errors and without leaks | 4974 | 7468 | not run | not run |
| my sum | mine, without the found errors | not run | not run | 9338 | 1073 |
| my sum | mine, everything except the leaks | not run | not run | 8881 | 952 |
| my sum | mine, everything | **4777** | **6041** | **8856** | **949** |
| shots | | 50 000 | 50 000 | 120 000 | 30 000 |

- **The sum helps by itself.** With Google's own noise it makes 5 to 11 % fewer failures than Google's best decoder.
- **The learned noise brings more.** It takes away another 14 to 22 % of the failures. Google tuned its noise on labels, I did not use any.
- **You need both.** In correlated matching my noise makes things 16 to 27 % worse than Google's. Matching wants errors that touch at most two detectors, so my bigger errors must be cut into pieces, and it takes one best story instead of the sum. Google's noise was tuned for such decoders. Mine describes the chip, and only a sum can use that.
- **Leak tracking matters only where leaks stay.** On Willow, where the hardware removes leakage in every round, switching it off changes almost nothing (8881 against 8856, 952 against 949).

Script: `whatgains.py` and `whatgainsw.py`, numbers in `gains_summary.json`.

### Online

A decoder that runs next to the chip cannot see the future. The sum itself only moves forward in time. Only the guides of step 3 look ahead, so I limited them. Validation shots of the 72-qubit chip, 3000 shots:

| the decoder sees | failures |
|---|---|
| everything | 381 |
| 6 rounds ahead | 379 |
| 4 rounds ahead | 383 |
| 3 rounds ahead | 385 |
| 3 rounds ahead, but not to judge leaks | 387 |
| Google's best, sees everything | 464 |

Three rounds are enough. The test on fresh shots says the same: 34 381 failures online against 34 263 offline. The online version runs three rounds behind the chip. I checked this directly: random changes of the detections further ahead leave every step of the sweep unchanged (`causal.py`).

### Speed

CPU time per round and shot, on one core of an idle machine with AVX-512. The failures are on 20 000 validation shots of the 72-qubit chip with leakage removal (10 and 30 rounds, X and Z).

| cut | states kept at most | time per round | failures |
|---|---|---|---|
| 0.01 | 300 | 48 µs | 1524 |
| 0.003 | 500 | 58 µs | 1411 |
| 0.001 | 1000 | 79 µs | 1365 |
| 0.0003 | 1000 | 120 µs | 1354 |
| 0.0001, the online version of the tests | 1000 | 182 µs | 1361 |
| two levels, the offline version of the tests | 1000 | 148 µs | 1362 |
| Google's best decoder | | | 1720 |

A cut ten times coarser than in my tests is 2.3 times faster, and the failures stay the same within the noise. At 48 µs the decoder still makes 11 % fewer failures than Google's best.

The time depends on the noise. The quieter the chip, the fewer stories stay alive. With the offline settings of the tests, a round takes 0.09 ms on Willow at d = 5, 0.34 ms on the 72-qubit chip without leakage removal, and 0.64 ms on Willow at d = 7.

**Bigger codes.** In simulation, with 0.3 % uniform noise and no leakage, the time per round grows about like the area of the code (`scale.py`, cut 0.0001, idle machine). At the same cut the search lost nothing that I could measure against one that is 10 to 100 times finer.

| d | 5 | 7 | 9 | 11 |
|---|---|---|---|---|
| time per round | 23 µs | 49 µs | 84 µs | 143 µs |

Real chips are noisier than this, so they cost more.

## Does it really find the leaks?

The chip never tells, so I checked in another way. I took the rounds where the decoder thinks a qubit is leaked and counted how often each check fires. These are the seven qubits that leak most, on the 72-qubit chip without leakage removal.

| | checks next to the leaked qubit | all other checks |
|---|---|---|
| usual | fire in 6 to 16 % of the rounds | |
| while the decoder says "leaked" | 50 to 61 % | move by less than 3 percentage points |

So the checks around a leaked qubit behave like coin flips, and nothing else moves. This is what the leak picture predicts. The check is partly circular, because the decoder finds the leaks from the same detections. So I repeated it on shots drawn from my model, and the numbers agree (difference 2 % on average).

Google gives an outside check. In the paper on its older Sycamore chip it names two data qubits, 2_4 and 2_6, that leak more than usual ([2207.06431](https://arxiv.org/abs/2207.06431), supplement XVI A). I learned the leak rates from the same experiment without labels, four times: two halves of the shots, two bases. All four times 2_4 comes first and 2_6 second. Qubit 2_4 is leaked 4 to 5 % of the time and stays leaked for 12 to 13 rounds, about 12 µs. Qubit 2_6 is leaked about 2.4 % of the time and stays for 21 rounds, about 20 µs. Google gives roughly 10 µs for both. The full list is in `extensions/results/leaktrack_sycamore_leaky_qubits.json`.

## What still goes wrong

- **The beam is not the limit.** At d = 5 a search 17 times slower changes 263 failures to 256 on 2000 real shots of 30 rounds. At d = 7 the slow level on every shot saves 2.5 % (973 to 949), so the final version uses it there. A cut ten times finer than that brings nothing more (432 to 427 at 10 and 30 rounds, p = 0.5).
- **The noise model is.** On the 72-qubit chip real shots still fail 12 to 16 % more often than my final model predicts, at 20 and at 30 rounds. Close errors now come together about as often as the model says, and the extra failures are spread over all rounds. My rough estimate is that a perfect noise model would save 5 to 10 % more failures.
- **The noise moves in time.** The run with 10 rounds is noisier than the others: its detectors fire 1.4 to 1.9 % more often than my model says, and the chip fails 26 to 34 % more often. A model that learns from this file alone brings the gap down to 17 and 20 %. The noise also moves inside one file. One error rate of qubit (7,5) changes by a factor of 4 between runs. Still, learning every run on its own did not reduce the failures (1825 against 1816).
- **On Willow at d = 7 the gap is larger.** The chip fails 1.2 to 1.4 times as often as my model says, at 10 and 30 rounds. I looked for the reason in four places.
  - *The search.* On shots drawn from the model itself, the final setting fails 2 % more often than the best possible decoder. So it is not the search.
  - *Noise that differs from run to run.* Most error rates differ by 3 to 4 % between runs, a few by a factor of 5 to 10. I corrected them with one step of a Kalman filter, from the syndromes of each run. The model then explains the data much better, but the failures stay the same: 949 before, 951 after, in 30 000 shots. So the decoder tolerates such changes and needs no new calibration for every run.
  - *Noise that changes inside a run.* A few check qubits switch between quiet and noisy within 10 to 1000 shots. The chip as a whole does not. Baral ([2612.09243](https://arxiv.org/abs/2612.09243)) finds the same in the same data: four qubits cause most of these bursts.
  - *Errors far apart that belong together.* They exist (the readout lines above), but they are too weak. I let the search look up to 8.7 sites away. The new pairs above 4 standard errors add 0.004 errors per round. The model already has 1.7.

  The extra failures are spread over all rounds, all places and all confidence levels. Google sees the same with its own noise model: it predicts a 20 % larger gain from d = 5 to d = 7 than the chip shows, and the paper says that "most but not all error effects in our processor have been captured".
- **Labels do not help at d = 5.** Training on 200 000 labelled shots gave at most 0.6 %.
- **The search skips the last readout.** It counts errors only in the middle rounds. In the d = 7 runs of Willow two data qubits, (6,9) and (7,8), are read out wrong together in 1 % of the shots, in X and in Z. My model does not know this. It happens once per shot, so in long runs it costs little.
- **It is too sure of itself in some shots.** In long runs one logical value can drop out of the quick pass, and the decoder then reports near certainty. At 50 rounds up to 6 % of these shots are wrong. A finer search changes the confidence but not the decision.

## What is new, and what is not

Not new, and cited above or here:

- the sweep with merging and pruning (Frontier, Guided Frontier, HAMLD),
- learning error rates from syndromes and searching for error pairs (Cao et al., NVIDIA, Riverlane), and learning average leakage from syndromes by matching moments ([2612.24639](https://arxiv.org/abs/2612.24639)),
- a hidden Markov model per qubit that flags leakage (Varbanov et al., [2002.07119](https://arxiv.org/abs/2002.07119)),
- a neural network that finds lost qubits from the syndrome ([2604.14269](https://arxiv.org/abs/2604.14269), simulation, up to d = 7),
- finding lost qubits from checks that look random ([2607.29603](https://arxiv.org/abs/2607.29603), simulation),
- the physics of a leaking CZ gate, and the fact that its flips mark a leak (Miao et al. [2211.04728](https://arxiv.org/abs/2211.04728), Varbanov et al.),
- drawing complete error stories that fit a syndrome: the worm decoder does it in order to decode ([2603.05428](https://arxiv.org/abs/2603.05428)),
- the whiteness test and byte-pair encoding themselves. They are standard tools for Kalman filters and for language models.

New, as far as I found:

- a decoder that adds up the hidden leak histories inside a near-optimal sum, from the syndrome alone, with no network,
- the elimination step that makes a leaked qubit almost free,
- learning the leak rate and leak time of every qubit inside the same sum, without labels,
- learning which gate makes the leaks, as events inside the decoder, and a leaked qubit that is absent with learned flip chances,
- a whiteness test that shows where the decoder's noise model is wrong,
- a decoder that finds the errors its noise model is missing: it draws error stories from its own sum, counts which errors come together, merges them and learns again, without labels,
- a test of all this on real chips.

The closest work in spirit is a tensor network decoder for noise with a hidden environment ([2412.13739](https://arxiv.org/abs/2412.13739)). It was tested in simulation on the 5-qubit and Steane codes. I read Frontier only through its abstract and through Guided Frontier. My search covered arXiv up to 25 December 2026 and is not complete.

## Limits

- **At d = 3 on Willow it needs labels** to reach AlphaQubit. Without them it is 6 % worse.
- **I compare with the decoders Google shipped.** Google's neural decoder has no published output for these shots. Google tuned the noise model of its matching decoders on a separate calibration set of 13 rounds, taken just before the experiment ([2408.13687](https://arxiv.org/abs/2408.13687), supplement). So my test shots did not help Google.
- **Most of the gain without leakage is not new.** With leakage removal the 20 % comes from the near-optimal sum and the learned noise. Both ideas exist.
- **On ibm_berlin leak tracking itself does not help** when the noise is learned with labels. My decoder beats the neural decoder there for other reasons, and my UML decoder is as good at d = 3.
- **On the stability runs it is not my best decoder.** VoteNet + StreamNet makes 2 % fewer failures.
- **Speed.** It is far from the 1 µs per round that a superconducting chip needs. For atoms and ions, where a round takes a millisecond or more, it is fast enough.
- **Confidence.** The fast version is too sure of itself. Anyone who uses the log-odds, for example to throw away doubtful shots, needs the slow version.

## Code

Everything is in `extensions/leaktrack/`. Its README says how to run it.

- **Start with `simple.py`.** It is the whole decoder in 60 lines of plain Python. It is slow, and it agrees with the fast engine.
- **For your own Stim circuit use `decoder.py`.** It learns the noise from the detections and decodes. In a simulated test with three leaky qubits it made 40 failures in 6000 shots after learning. Told the true noise, it made 38. Matching made 142.

The parts behind the results:

- **The decoder** is one C++ file, `lt11.cpp`, with a Python wrapper, `lt11.py`. Older engines compute the same sums more slowly: `lt6.cpp` and `lt9.cpp` scored the first tests, `lt10.cpp` the fresh test on the 72-qubit chip. I checked every new engine against the one before on validation shots (`same.py`, `lt10same.py`, `lt11test.py`). No decision ever differed.
- **The model.** `model.py` and `g72.py` turn a Stim circuit into the model. `absent.py`, `absent2.py` and `trimg.py` make version 2, `pairx.py` and `fastmodel.py` the final version.
- **Learning.** `s72.py` runs EM. `pairs.py` and `pairs5.py` are the first search for error pairs. `mmi.py` is the training on labels.
- **The found errors.** `psample.py` draws the stories, `cooc2.py` counts, `emx2.py` learns again. `passes.sh` and `passes2.sh` run the whole loop.
- **Tests.** `gpipe.py`, `gev.py` and `gscore.py` for the 72-qubit chip, `sycpipe.py` and `sscore.py` for Sycamore, `wilpipe.py`, `wscore.py` and `wlong.py` for Willow, `xtest.py` and `gscore4.py` for the final version.
- **The clock.** `oscil.py` and `clocktab.py` find it in raw detections, `clkem.py` gives it to the decoder, `roundpat.py` looks at all detector pairs, `swaptoy.py` is the toy model.
- **Checks.** `exact.py` compares with the full list of leak histories, `causal.py` proves that the online version does not look too far ahead, `closure2.py` compares the chip with the model.

The frozen settings are in the `FROZEN_*.json` files, the scores in `extensions/results/`.

Eight of the 27 simulated sets were decoded with a faster version of the code. On 810 shots both versions gave the same answers.
