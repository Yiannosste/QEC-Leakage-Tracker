# How fast are the decoders?

A decoder for a real chip has to keep up with it.
Google's Willow runs one error-correction round every 1.1 µs.
If the decoder is slower than that, a backlog builds up and the computer stalls.
So I timed every decoder in this project on the shots of the simulated test sets.

## Setup

- One CPU core, one shot at a time (batch 1). That is the honest number for a live decoder.
- Shots from the leaky sampler: p = 3·10⁻³, p_L = 2·10⁻³, τ = 10. 300 shots per point, 100 for belief-matching.
- LeakFlag is the `lf1` model (135 k parameters). LeakFlag + BM uses the gate from [04_general_decoder.md](04_general_decoder.md).
- Code: `code/bench_latency.py`. Raw numbers: `results/latency.json`.

## Median time per shot

| d | T | MWPM | belief-matching | LeakFlag net | LeakFlag + MWPM | LeakFlag + BM |
|---|---|---|---|---|---|---|
| 3 | 20 | 5 µs | 4.8 ms | 3.9 ms | 4.3 ms | 8.8 ms |
| 3 | 50 | 11 µs | 12.7 ms | 8.2 ms | 9.4 ms | 21.4 ms |
| 5 | 10 | 7 µs | 9.3 ms | 3.9 ms | 4.5 ms | 13.5 ms |
| 5 | 20 | 17 µs | 22.5 ms | 6.4 ms | 8.1 ms | 29.4 ms |
| 5 | 50 | 61 µs | 57.3 ms | 14.1 ms | 19.5 ms | 77.6 ms |
| 7 | 10 | 18 µs | 22.9 ms | 5.7 ms | 7.5 ms | 29.6 ms |
| 7 | 20 | 45 µs | 56.3 ms | 12.1 ms | 16.4 ms | 64.3 ms |
| 7 | 50 | 166 µs | 130.7 ms | 23.1 ms | 35.9 ms | 164.8 ms |

Per round at d = 7, T = 50:

- MWPM: 3.3 µs. Close to real time already (PyMatching is C++ under a Python call).
- LeakFlag net: 0.46 ms. About 400 times too slow.
- Belief-matching: 2.6 ms. About 2 400 times too slow.

## What this means

- **None of the leakage-aware decoders is real-time on a CPU.** MWPM is. That is expected: every serious real-time decoder runs on an FPGA or an ASIC.
- **LeakFlag + MWPM is the fast option.** It costs about one LeakFlag pass plus a reweighted matching. The leakage gain is a bit smaller than with belief-matching (see note 04), but it skips BP, the slowest part.
- **Belief-matching is the wall.** At d = 7 it is 4 to 6 times slower than the network. A fast LeakFlag does not help if BP stays on the path.
- **Batching on a CPU does not help** past d = 3 (`leakflag_net_batch256_ms_per_shot` in the raw file). My guess is that memory, not arithmetic, is the limit.

## What an FPGA would need

These are estimates from counting multiply-adds, not a measurement.

- LeakFlag does about 129 k multiply-adds per check per round (3 blocks: message passing, GRU, windowed attention, feed-forward), plus a small head per qubit.
- That is 1.1 M multiply-adds per round at d = 3, 3.4 M at d = 5 and 6.8 M at d = 7.
- To keep up with a 1.1 µs round: about 1, 3 and 6 TMAC/s. FPGAs with AI engines (AMD Versal class) list this much 8-bit throughput on paper. A mid-range FPGA does not.
- Two changes would make it realistic:
  1. **Stream it.** The GRU reads time in both directions, so LeakFlag waits for the whole shot. A causal GRU with a fixed look-ahead of the attention window (8 rounds, about 9 µs on Willow) would let it run round by round.
  2. **Shrink it.** Hidden size 48 → 24 cuts the work about 4 times.
  I tried both in one model, next section.
- The flag only reweights the matching graph. So the FPGA side is LeakFlag plus a matcher that accepts new weights each round, for example a sparse-blossom or union-find core.

## A streaming, smaller LeakFlag

I trained `lfs1` exactly like `lf1` (1.5 h, d = 3 and 5 only), with three changes:

- **Causal.** The GRU and the attention only look back. A flag for round r is ready 3 rounds later (`--causal 1 --look 3` in `code/leakflag.py`). I checked it: changing one round moves only the flags from 3 rounds before it onward.
- **Smaller.** Hidden size 24 instead of 48: 39 k parameters instead of 135 k.
- **Cheaper.** 1.95 M multiply-adds per round at d = 7 instead of 6.8 M, so about 1.8 TMAC/s to keep up with a 1.1 µs round.

ρ and the threshold were tuned on validation sets, then I scored the 27 test sets once with reweighted MWPM (`results/leak_test_lfs1.json`).

| d | T | p_L | MWPM | `lf1` + MWPM | `lfs1` + MWPM | `lfs1` vs `lf1` | p |
|---|---|---|---|---|---|---|---|
| 5 | 10 | 0.002 | 0.0461 | 0.0306 | 0.0298 | −3 % | 0.31 |
| 5 | 50 | 0.002 | 0.2929 | 0.2213 | 0.2186 | −1 % | 0.28 |
| 7 | 10 | 0.002 | 0.0356 | 0.0168 | 0.0170 | +1 % | 0.74 |
| 7 | 20 | 0.002 | 0.1155 | 0.0563 | 0.0546 | −3 % | 0.17 |
| 7 | 50 | 0.002 | 0.3225 | 0.2076 | 0.2024 | −3 % | 0.03 |
| 7 | 50 | 0 | 0.0114 | 0.0109 | 0.0123 | +12 % | 0.002 |
| 3 | 10 | 0.002 | 0.0624 | 0.0699 | 0.0732 | +5 % | 0.001 |

- **At d = 5 and 7 the streaming model is as good as the full one.** Within ±6 % in 17 of 18 sets, and still 25 to 55 % fewer errors than MWPM with leakage.
- **At d = 3 it is 3 to 8 % worse than `lf1`.** Neither helps MWPM at d = 3 (see note 04).
- **One bad set:** d = 7, T = 50 without leakage, +12 % against `lf1`. A gate as in note 04 should fix it. I have not tried it on `lfs1`.
- **On a CPU it is barely faster** (16.7 ms instead of 23 ms per shot at d = 7, T = 50, `results/latency_lfs1.json`). PyTorch overhead dominates at this size. The gain is for hardware: 3.5 times fewer multiply-adds, and it can run round by round. This benchmark still decodes the whole shot at once.

## Caveats

- PyTorch and the beliefmatching package on one cloud core, no tuning. An optimized network and a C++ BP would both be faster, so the ratios matter more than the absolute times.
- The reweighted MWPM rebuilds edge weights in Python for each shot. That adds 0.4 to 13 ms and is pure overhead.
- I did not time the GNN-RNN yet.
