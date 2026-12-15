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

## What this does not show yet

- MWPM is the only baseline here. Correlated matching, belief matching, BP-OSD and tensor-network decoders come from the baseline benchmark.
- No comparison with the GNN-RNN on these sets: its released models are trained without leakage and live on Zenodo.
- Simulation only. LeakFlag needs the circuit, not just an error model, so the ibm_berlin memory runs need another route. GenNet+M on those runs is in [06_ibm_memory.md](06_ibm_memory.md).
- One seed, one leakage model (τ = 10, every qubit leaks at the same rate).
- ρ and the threshold were picked on validation sets, not the test sets.

## Reproduce

```bash
cd extensions/code
python leakflag.py --tag lf1 --hours 1.5                       # or use models/lf1.pt
python eval_leak.py --ckpt ../models/lf1.pt --tag lf1 --tune 1 # tune on validation, then score the test sets
```
