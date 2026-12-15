# The general decoder on the ibm_berlin memory runs

GenNet has no weights tied to a code size. So one network should decode every memory patch on the chip.
Here I train one GenNet+M on all three ibm_berlin memory patches at once and score their test split once.

## Setup

- Data: `memory_d3_q36`, `memory_d3_q85`, `memory_d5_q85` (Zenodo 23335425). T = 5, 10, 20, 30, 50. 100 000 shots per run.
- Split: the one of Lange et al. (seed 42, 80/10/10, trivial and non-trivial shots split apart). My MWPM gives exactly their published MWPM numbers on test, so the shots are the same.
- Model: GenNet+M, 138 000 parameters, one model for all 15 runs. It gets the MWPM decision on the calibrated error model as input and learns when to overturn it.
- Training: 3 hours on 4 CPU cores, 22 000 steps of 64 shots. Each batch is real training shots, or (25 % of the time) shots sampled from that run's calibrated error model. The checkpoint is picked on validation.
- Graph: the chip coordinates rotated by 45 degrees, as Lange et al. do, and then mirrored. Without the mirror the 8 direction sectors are off by 90 degrees from Stim's rotated memory graph. With it they match: same neighbour counts per sector, same sectors carry the logical observable.

## Result (test split, scored once)

| patch | T | MWPM | GNN-RNN | GenNet+M |
|---|---|---|---|---|
| d3 q36 | 5 | 0.1298 | 0.1001 | 0.1005 |
| | 10 | 0.2508 | 0.1654 | 0.1713 |
| | 20 | 0.3214 | 0.2319 | 0.2437 |
| | 30 | 0.4313 | 0.2797 | 0.3165 |
| | 50 | 0.4319 | 0.3616 | 0.4024 |
| d3 q85 | 5 | 0.1098 | 0.0704 | **0.0670** |
| | 10 | 0.2107 | 0.1208 | 0.1232 |
| | 20 | 0.3269 | 0.2064 | 0.2118 |
| | 30 | 0.3993 | 0.2717 | 0.2909 |
| | 50 | 0.4580 | 0.3595 | 0.3891 |
| d5 q85 | 5 | 0.1270 | 0.0904 | 0.0984 |
| | 10 | 0.2769 | 0.1931 | 0.2111 |
| | 20 | 0.4092 | 0.3221 | 0.3612 |
| | 30 | 0.4699 | 0.4109 | 0.4500 |
| | 50 | 0.4937 | 0.4847 | 0.4943 |

Pooled errors over the 150 000 test shots:

| decoder | errors | against MWPM |
|---|---|---|
| MWPM | 48 468 | |
| GNN-RNN (Lange et al., one model per patch) | 36 688 | −24.3 % |
| GenNet+M (one model for all patches) | 39 315 | −18.9 % |

- GenNet+M cuts MWPM's errors by 19 %. The GNN-RNN cuts them by 24 %. So I am 7 % behind it.
- I beat it in 1 of 15 runs (d3 q85, T = 5). I am level at T = 5 on q36 and within 2 to 5 % at T = 10 and 20 on both d = 3 patches.
- The gap grows with T and with d. At T = 50 on d = 5 nothing beats MWPM by much, the GNN-RNN included.

Results: `results/ibm_memory_gmi1_test.json` (and `_val.json`).

## What this says

The size-free decoder works on real hardware. One network of 138 000 parameters decodes d = 3 and d = 5 patches on two parts of the chip and beats MWPM on 14 of 15 runs.
It is not yet as good as the GNN-RNN on memory. Two things are against it here, and neither is fixed yet:

1. **Training time.** Validation was still falling when the 3 hours ran out (0.2612 at the last step). The GNN-RNN trains in three stages, two of them on large simulated sets, on a GPU.
2. **Long runs.** The network sees ±8 rounds through attention and the rest through a GRU. At T = 30 and 50 it has to carry the Pauli frame across the whole shot, and that is where it loses most. The same weak spot showed up in the vote network (paper, Section 8).

Honest caveats: one seed, one training run, the GNN-RNN numbers are their published ones (same shots, not rerun by me).

## Next

- Train longer, or start from a simulation checkpoint (the sectors now line up, so `--init` works).
- Rebuild the memory circuits from `raw_jobs` so LeakFlag can run here. That is where the simulation gain was largest (d = 5 and 7).

## Reproduce

```bash
cd extensions/code
python train_gen_ibm.py --tag gmi1 --hours 3 --val_max 2000 --eval_every 1000
python train_gen_ibm.py --tag gmi1 --final 1      # scores val and test once
```
