# One decoder for every code size

StreamNet has one learned embedding per check of the d = 3 patch. So it runs on that patch and nowhere else.
Here I build decoders whose weights do not depend on the code, and test them on d = 3, 5 and 7 with leakage.

## Leakage on any circuit

Stim has no leakage, so I add it on top of the Pauli noise (`code/leaky_sampler.py`).
Every qubit leaks with probability p_L per round and returns with probability 1/τ.
While leaked, it gets a random Pauli at every tick.
So its gates kick their partners at random, and the checks next to it read noise.
With p_L = 0 the sampler matches Stim's own sampler.

Test sets: rotated surface-code memory with the circuit noise of Lange et al., p = 3·10⁻³, τ = 10 rounds.
d = 3, 5, 7, T = 10, 20, 50, p_L = 0, 10⁻³, 2·10⁻³. 20 000 shots each, fixed seeds, scored once.

## What I tried

1. **GenNet** (`code/gennet.py`). One stream per check, as in StreamNet. Checks pass messages to their neighbours, sorted into 8 direction sectors, so a message depends on where it comes from, never on which check sent it. Over time: a GRU plus attention inside a window of ±8 rounds. It learns, but on 4 CPU cores far too slowly to reach MWPM at d = 5.
2. **GenNet+M**. The same network, given the MWPM decision and the matching path as input, learns when to overturn it. About 5 % ahead of MWPM on validation after 20 minutes. Paused.
3. **LeakFlag + matching** (`code/leakflag.py`, `code/leak_matching.py`). The network only guesses which qubit is leaked in which round. Matching does the rest: the edges of every error that can hit a leaked qubit get cheaper. Stim's error explanations tell me which edges those are, for any circuit. The guess has a dense label in simulation (one per qubit and round), so it trains in 90 minutes.

LeakFlag was trained on d = 3 and 5 only. d = 7 is new to it.
The oracle is the same matching given the true leakage record. No flag-plus-matching decoder can beat it.

## Result

| d | T | p_L | MWPM | LeakFlag | oracle | LeakFlag vs MWPM |
|---|---|---|---|---|---|---|
| 3 | 10 | 0 | 0.0219 | 0.0237 | | +8 % |
| 3 | 10 | 0.002 | 0.0624 | 0.0699 | 0.0688 | +12 % |
| 3 | 50 | 0.002 | 0.2773 | 0.2932 | 0.2893 | +6 % |
| 5 | 10 | 0 | 0.0069 | 0.0061 | | −11 % |
| 5 | 10 | 0.001 | 0.0244 | 0.0163 | 0.0131 | −34 % |
| 5 | 20 | 0.002 | 0.1200 | 0.0805 | 0.0677 | −33 % |
| 5 | 50 | 0.002 | 0.2929 | 0.2213 | 0.1930 | −24 % |
| 7 | 10 | 0 | 0.0021 | 0.0018 | | −12 % |
| 7 | 10 | 0.002 | 0.0356 | 0.0168 | 0.0127 | −53 % |
| 7 | 20 | 0.001 | 0.0506 | 0.0254 | 0.0202 | −50 % |
| 7 | 50 | 0.002 | 0.3225 | 0.2076 | 0.1603 | −36 % |

All 27 sets are in `results/leak_test_lf1.json`.

- **d = 5 and 7 with leakage:** LeakFlag cuts MWPM's errors by 24 to 53 %, in all 12 sets. Exact McNemar p < 10⁻¹⁷ in every one.
- **The gain grows with distance.** About a third at d = 5, about a half at d = 7. And d = 7 was never in training.
- **Without leakage:** level with MWPM at d = 5 and 7 (−2 to −12 %; significant only at d = 5, T = 10, p = 0.04).
- **d = 3:** LeakFlag is 1 to 12 % worse than MWPM. The oracle is worse too, so the problem is the reweighting, not the guess. At d = 3 a cheap edge near a leaked qubit is already most of a logical error.
- LeakFlag gets 70 to 85 % of the way from MWPM to the oracle.

## LeakFlag on top of belief-matching

The baseline benchmark ([05_offline_baselines.md](05_offline_baselines.md)) showed that MWPM is too weak a bar.
Belief-matching and correlated matching beat LeakFlag + MWPM without leakage, and at d = 3 exact maximum likelihood beats even the oracle.
So I moved the flags one step earlier (`code/leak_bm.py`).
Belief-matching first runs belief propagation (BP) on the full error model, then matches with the BP posteriors.
I raise the BP prior of every error mechanism that acts on a flagged qubit in that round: p → p + (1 − 2p) ρ π.
ρ = 0.15, picked on validation sets. Same LeakFlag model `lf1`, same 27 test sets, scored once.

All decoders on the same shots (`results/memory_leak_table.md`, built by `code/compare_memory.py`):

| d | T | p_L | belief-matching | best blind decoder | LeakFlag + BM | oracle + BM | vs best blind |
|---|---|---|---|---|---|---|---|
| 3 | 10 | 0.002 | 0.0551 | 0.0485 (exact ML) | 0.0430 | 0.0357 | −11 % |
| 3 | 20 | 0.002 | 0.1183 | 0.0990 (exact ML) | 0.0930 | 0.0772 | −6 % |
| 5 | 10 | 0.002 | 0.0382 | 0.0382 (BM) | 0.0227 | 0.0165 | −40 % |
| 5 | 20 | 0.001 | 0.0482 | 0.0482 (BM) | 0.0280 | 0.0237 | −42 % |
| 5 | 50 | 0.002 | 0.2607 | 0.2607 (BM) | 0.1782 | 0.1450 | −32 % |
| 7 | 10 | 0.002 | 0.0256 | 0.0256 (BM) | 0.0126 | 0.0077 | −51 % |
| 7 | 20 | 0.002 | 0.0948 | 0.0948 (BM) | 0.0401 | 0.0282 | −58 % |
| 7 | 50 | 0.002 | 0.2808 | 0.2808 (BM) | 0.1567 | | −44 % |
| 5 | 20 | 0 | 0.0074 | 0.0074 (BM) | 0.0087 | | +18 % |
| 7 | 50 | 0 | 0.0055 | 0.0046 (corr.) | 0.0067 | | +46 % |

"Blind" means the decoder gets the leak-free error model: MWPM, correlated matching, belief-matching, BP-OSD, exact ML (d = 3 only).
p is the exact McNemar test against the best blind decoder of each set, on the same shots.

- **d = 5 and 7 with leakage:** 32 to 58 % fewer errors than belief-matching, in all 12 sets, p < 10⁻⁹.
- **d = 3 with leakage:** better than exact maximum likelihood at p_L = 2·10⁻³ (−5 to −11 %, p < 0.003), level at p_L = 10⁻³. Maximum likelihood is the best any decoder can do with the leak-free model. Knowing where leakage is beats it.
- **The gain grows with distance again:** about 35 % at d = 5, about 50 % at d = 7, which LeakFlag never saw.
- **Without leakage it loses:** 18 to 67 % more errors than the best blind decoder (+30 % against exact ML at d = 3). It flags qubits that are fine.
- I tried to fix that by fine-tuning LeakFlag for 25 minutes with p_L = 0 shots included (`lf2`), and by a grid over ρ and the flag threshold. On fresh validation sets (8 sets, 3 000 shots each, `results/lbm_select_val.json`) the best setting beat the current one by about 2 % on average, within noise. So I did not score it on the test sets. The no-leakage gap stays open. A fix needs more than a retrained guesser, for example a switch back to plain belief-matching when no flag is confident.
- LeakFlag + BM gets about 60 to 80 % of the way from belief-matching to the oracle.

## What this does not show yet

- No tensor-network decoder at d = 5 and 7, and no exact ML beyond d = 3.
- No comparison with the GNN-RNN on these sets: its released models are trained without leakage and live on Zenodo.
- Simulation only. LeakFlag needs the circuit, not just an error model, so the ibm_berlin memory runs need another route. GenNet+M on those runs is in [06_ibm_memory.md](06_ibm_memory.md).
- One seed, one leakage model (τ = 10, every qubit leaks at the same rate).
- ρ and the threshold were picked on validation sets, not the test sets.
- Belief-matching is slow: about 60 ms per shot at d = 7, T = 50 on one core.

## Reproduce

```bash
cd extensions/code
python leakflag.py --tag lf1 --hours 1.5                       # or use models/lf1.pt
python eval_leak.py --ckpt ../models/lf1.pt --tag lf1 --tune 1 # LeakFlag + MWPM: tune on validation, then score the test sets
python eval_leak_bm.py --ckpt ../models/lf1.pt --tag lf1 --tune 1 # LeakFlag + belief-matching
python compare_memory.py                                       # one table with the offline baselines
```
