# Stability decoding is a vote

A decoder for surface-code stability experiments on hardware with bursts and drift.
The full write-up is in [paper/paper.md](paper/paper.md).

## Result

Data: the 17 stability runs on `ibm_berlin` released by Lange et al. (arXiv:2610.03869), d = 3, T = 5 to 100.
Baseline: their released GNN-RNN model, which I reproduce exactly on their test split.

On the same 110 007 held-out test shots:

| decoder | parameters | errors | against GNN-RNN |
|---|---|---|---|
| MWPM | | 9 252 | +6.1 % |
| GNN-RNN (Lange et al.) | 1.6 M | 8 722 | |
| vote network | 300 k | 7 975 | −8.6 % |
| StreamNet | 63 k | 7 572 | −13.2 % |
| ensemble of the two | 363 k | 7 309 | −16.2 % |

The ensemble has a lower failure rate than the GNN-RNN in all 17 settings.
The 95 % paired interval excludes zero in 15 of them.
Exact McNemar test on the pooled shots: p = 10⁻⁷⁵.
A second training seed gives the same picture: 7 281 errors, again ahead in all 17 settings.
Averaging all four networks gives 7 229 errors (17.1 % fewer than the GNN-RNN).

The GNN-RNN is not the only rival. I also ran belief-matching, BP-OSD, correlated matching, exact max-likelihood (noise model refit on train shots only) and an AlphaQubit-style transformer on the same shots.
The best of them, the AlphaQubit-style model, makes 8 451 errors; the best classical one, belief-matching, 8 790.
None beats the ensemble on any run. Details in [notes/05_offline_baselines.md](notes/05_offline_baselines.md).

![Failure rate on the test split](paper/fig_main.png)

## The idea

1. A stability experiment gives T noisy readings of one bit. Decoding it is decoding a repetition code in time.
2. On the chip the readings have bursts and drift. The right receiver is a vote with one learned weight per round.
3. Two small recurrent networks do this. The vote network sums one vote per round. StreamNet keeps one stream per check, mixes the checks with attention, and combines per-check votes with the LDPC parity rule.

## What does not work

- A hidden Markov vote with 150 parameters breaks under rotated readout.
- In simulation with known leakage, matching with the true leakage record beats StreamNet.
- On memory experiments the recipe is ahead of the GNN-RNN only up to T = 20.
- A per-check stream model for memory experiments is worse than the plain vote network.

## Layout

| folder | content |
|---|---|
| `paper/` | the write-up and its figures |
| `notes/` | working notes: where the old tracker stood, the mapping to communications, the two estimators, the general decoder, the offline baselines |
| `code/` | all scripts |
| `models/` | trained checkpoints (`v1` vote network, `s1` StreamNet, `sim_s` simulation) |
| `results/` | benchmark outputs as JSON |

## Reproduce

Data goes to `data/` as described in the main README (Zenodo 23335425 and the GNN-RNN repository).

```bash
cd extensions/code
python eval_gnnrnn.py                                   # GNN-RNN logits on every run
python mwpm_bits.py                                     # MWPM decisions
python predict_votenet.py --name vote_v1 --ckpt v1      # uses models/v1.pt
python predict_votenet.py --name stream_s1 --ckpt s1    # uses models/s1.pt
python benchmark.py --decoders stream_s1 vote_v1 --stack stream_s1 vote_v1 --part test --out test_main
python figures.py --bench test_main --ours "stream_s1+vote_v1" --ours_label "This work (ensemble)"
python analyze_votes.py                                 # what the votes look like, paper/fig_votes.png
```

Training from scratch (four CPU cores, two to three hours each):

```bash
python train_votenet.py --tag v1 --epochs 30 --steps 300 --bs 512
python train_votenet.py --tag s1 --model stream --hidden 48 --epochs 30 --steps 300 --bs 256 --bs_long 128 --val_n 3000
```

Simulation (Section 7 of the paper):

```bash
python gen_sim.py
export LT_STAB=../../data/sim_stab EXT_OUT=../work_sim
python sim_baselines.py --runs <runs> --tracker 1
python train_votenet.py --tag sim_s --model stream --hidden 48 --cond 0 --runs <runs> --epochs 12 --steps 300 --bs 256 --bs_long 128
python predict_votenet.py --name stream_sim --ckpt sim_s --runs <runs>
python benchmark.py --no_gnn 1 --ref oracle --decoders stream_sim oracle --runs <runs> --out sim_test
```
