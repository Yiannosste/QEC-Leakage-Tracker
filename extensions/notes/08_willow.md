# LeakFlag on Google's Willow data

Google released its Willow surface-code memory runs: 105 qubits, d = 3, 5 and 7, up to 250 rounds, 50 000 shots per run (Zenodo 13273331).
They ship their own decoders' predictions with it, shot by shot.
So this is the strongest public test I can run: my decoder against Google's, on the same shots.

Short answer: on Willow, LeakFlag does not help. Willow removes leakage every round, and there is too little left to find.

## Setup

- Data: all 14 patches (9 at d = 3, 4 at d = 5, 1 at d = 7), both bases. Code: `code/willow_io.py`.
- Google's decoders, all with their RL-optimized prior: correlated matching, Harmony and Libra (ensembles of 51 correlated matchers).
- My base decoder: belief-matching with the same RL-optimized prior.
- One fix was needed. Google's last-round detectors list the data qubits' coordinates before the check's. My graph code took the first pair and built 12 fake checks at d = 5. Now it takes the check's pair (`fix_coords`).
- Shots per run, fixed before looking at any result:
  - [0, 2 000) of the 10-round runs: noise calibration for training.
  - [2 000, 4 000) of the 10- and 30-round runs of 4 patches: validation (picking ρ and the gate).
  - [5 000, 15 000): test. Not used, see below.
  - The 13-round runs are never used: Google tuned its prior on them.

## Training LeakFlag for Willow

LeakFlag needs simulated shots with a known leak record. I simulated Google's own circuits (`circuit_noisy_si1000.stim`) with my leakage model on top (`code/willow_sim.py`, `code/train_leak_willow.py`).

- The SI1000 noise in those files is too low: 0.028 detections per detector against 0.067 on the chip (d = 5). I scaled all noise by one factor per patch and basis, picked so the simulated rate matches the chip's calibration shots. The factors are 1.9 to 3.0.
- Leakage: p_L from 0 to 4·10⁻³ per round, lifetime τ = 2, 3 or 6 rounds (Willow removes leakage every round, so leaks are short).
- Trained on d = 3 and 5 only, from `lf1`, for 0.9 h. Validation flattened after 0.6 h.

While doing this I found a bug in my leakage sampler. Stim's FlipSimulator skipped the leak errors for the shots after the last full block of 64. My training batches of 48 shots therefore had no leakage noise at all, though their labels said otherwise, and the network learned nothing. The sampler now pads to 64. The old test sets are reproduced exactly with `legacy=True` (checked against a published count). There the bug touched only the last 32 of 20 000 shots per set, which got no leakage noise.

## How much leakage is on Willow?

Two checks, both on calibration or validation shots only.

1. **Bursts.** Leakage makes a check fire several rounds in a row. Given two detections in a row on one check, the chance of a third:

   | patch | chip | simulated, no leakage | simulated, p_L = 10⁻³, τ = 3 |
   |---|---|---|---|
   | d3 q6_7 | 0.124 | 0.095 | 0.133 |
   | d5 q4_7 | 0.119 | 0.090 | 0.144 |
   | d5 q6_9 | 0.131 | 0.114 | 0.159 |
   | d7 q6_7 | 0.126 | 0.104 | 0.156 |

   The chip sits between the two. There is some leakage, less than p_L = 10⁻³ with τ = 3.

2. **Flags.** The trained LeakFlag puts a confident flag (above 0.5) on about 4 % of chip shots at d = 5 and 7. It does this on 0.6 to 1.6 % of leak-free simulated shots, and on 8 to 18 % at p_L = 5·10⁻⁴.

So Willow's leakage removal works. A few percent of shots carry a leak, and those leaks are short.

## Result on validation shots

16 runs (4 patches, X and Z, 10 and 30 rounds), 2 000 shots each. Total failures:

| decoder | failures | vs belief-matching |
|---|---|---|
| belief-matching (mine, RL prior) | 3 383 | |
| Google correlated matching | 3 409 | +1 % |
| Google Harmony | 3 237 | −4 % |
| Google Libra | 3 185 | −6 % |
| LeakFlag + belief-matching, best ρ and gate | | +0.5 % on average per run |

- **LeakFlag never beat plain belief-matching** on these shots, at any of the 9 settings (ρ = 0.08, 0.15, 0.3; gate 0, 0.3, 0.5). Larger ρ was worse.
- **The flags on chip shots do not point at errors the decoder misses.** Gated settings, which only touch the flagged 4 %, were worse than plain belief-matching too.
- My belief-matching is level with Google's correlated matching. Libra is the best decoder here, 6 % ahead.

Validation picked "no flags". So I did not score LeakFlag on the Willow test shots, the same rule as for `lf2` in note 04.

## What this means for the paper

- LeakFlag helps where leakage lives long: no leakage removal, τ of about 10 rounds (note 04: 32 to 58 % fewer errors at d = 5 and 7). ibm_berlin is that kind of chip.
- On a chip that removes leakage every round, there is little to gain, and a decoder trained on a simple leakage model does not find it.
- This is a useful negative result. It says where a leakage-aware decoder is worth its cost.

## Caveats

- My leakage model is simple: a leaked qubit randomizes its gates, and leaks are independent. Willow's real leakage (for example leakage spreading through CZ gates, then removal) is different.
- The noise model is Google's SI1000 scaled up. It overestimates repeat detections (chip 0.21, simulated 0.27 to 0.33 for a detection right after a detection). A better simulated noise model could change the picture.
- Only 2 000 validation shots per run. A 1 % effect would need about 10 times more.
- Belief-matching costs about 40 to 60 ms per shot at d = 5, 30 rounds, so I did not run the full test set for the baselines.

## Reproduce

```bash
cd extensions/code
# data: cat willow_105Q.tar.gz.part* | tar -xzf -  into extensions/data/willow/
python willow_sim.py                                              # noise scales from calibration shots
python train_leak_willow.py --tag lfw3 --init ../models/lf1.pt --hours 1.5 --lr 1e-3 --taus 2 3 6
python eval_willow.py --ckpt ../models/lfw3.pt --tag lfw3 --tune 1    # validation; stop before the test loop
```
