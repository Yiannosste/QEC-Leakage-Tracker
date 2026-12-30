# The leak tracking decoder: code

A decoder that follows leaked qubits, learns the noise of the chip from the syndrome alone, and finds the errors that its own model is missing.
The idea and all results are in [notes/12_leak_tracking.md](../notes/12_leak_tracking.md).

## Try it

```bash
pip install stim pymatching numpy scipy numba matplotlib
cd extensions/leaktrack
python simple.py        # the decoder in plain Python against the fast engine
python decoder.py       # learns an unknown noise from simulated shots, then decodes others
```

It needs Linux and g++ (on Windows, use WSL). The engine compiles itself the first time.
On a CPU without AVX-512 it is 2 to 8 times slower. The decisions stay the same, apart from rare shots at the edge of the pruning.

**Start with [simple.py](simple.py).** It is the whole decoder in 60 lines of plain Python, slow and easy to read.

**To decode your own Stim circuit, use [decoder.py](decoder.py):**

```python
from decoder import Decoder
d = Decoder(circuit)          # the rates in the circuit are only a first guess
d.learn(detections)           # no labels
flips = d.decode(detections)  # or d.decode(detections, online=True)
print(d.leaky())              # which qubits leak the most
```

On 6000 simulated shots (d = 5, 15 rounds, three qubits that leak a lot) this makes 40 logical errors. With the true noise given it makes 38. Matching makes 142.

This class has the basic model: ordinary errors plus leaked qubits. The Google results also use the parts below.

## Files that matter

| part | files |
|---|---|
| fast engine | `lt11.cpp`, `lt11.py` (newest). `lt9`, `lt10` are older and give the same sums |
| model from a circuit | `lt2.py` (`LT.from_circuit`), `lt3.py`, `lt5.py` |
| learning the rates (EM) | `s72.py`, `vq.py`, `gpipe.py`, `wilpipe.py`, `sycpipe.py` |
| leaks born in a CZ gate, absent qubits | `gate.py`, `vg.py`, `absent.py`, `absent2.py` |
| check of the noise model | `fsamp2.py`, `innov2.py`, `gapr2.py`, `closure2.py` |
| Willow d = 3, without and with labels | `w3pass.sh`, `w3lab.sh`, `lab3.py` (training with labels), `mk_freeze3.py` |
| errors that follow a clock | `oscil.py` (finds them in the raw detections), `clocktab.py`, `clock.py` and `clkem.py` (learns the rate of every round) |
| does the noise repeat a pattern over the rounds? | `roundpat.py` and `clockall.py` (all detector pairs, raw detections), `swaptoy.py` (toy model of two qubits with echo pulses), `clkscore.py` (the test of the decoder that knows the clock) |
| does the noise move from run to run? | `kalman.py` (moves all rates with one Kalman filter step, from simple counts), `kalmanval.py` (does it help? no) |
| far-apart checks that fire together, and the readout lines | `fardir.py`, `wiring.sh`, `fig_wiring.py` |
| what the model still misses | `resid.py`, `hot.py`, `deep7.py` (how much the search loses), `lerr.py` (where the failures are), `clus.py`, `clus2.py` |
| where the gain comes from: the noise model or the sum? | `whatgains.py` (72 qubits), `whatgainsw.py` (Willow), `dems.py` (turns noise models into each other), `gainsjson.py` (adds up) |
| the search for missing errors | `psample.py` (draws error histories), `cooc2.py` (counts pairs), `pairx.py` (adds them), `emx2.py` (learns again), `passes2.sh` (all steps) |
| ibm_berlin, against the neural decoder GNN-RNN | `berlin.py` (model and learning), `berlin_run.sh` (all steps), `berlin_find.py` (missing errors), `berlin_lab.py` (labels), `berlin_test.py` and `berlin_sum.py` (the test), `gnn_willow.py` (its published Willow numbers) |
| the stability runs of ibm_berlin | `stab.py` (model), `stab_dev.py` (learning without labels), `stab_lab.py` (with labels), `stab_find.py` (missing errors), `mk_freeze_stab.py`, `stab_test.py` and `stab_sum.py` (the test) |
| one-time tests | `FROZEN_*.json` (settings, committed before the test), `gev.py`, `xtest.py`, `sycpipe.py`, `wilpipe.py` |
| scores | `gscore.py`, `gscore4.py`, `sscore.py`, `wlong.py`, `w5compare.py`, `wscore.py` |
| figures | `fig_*.py` |

The other scripts are checks and ideas that did not work. I keep them because the note mentions them.

## Data

Set these paths before you run a pipeline:

| variable | data |
|---|---|
| `G72_ROOT` | Google 72-qubit chip, surface code set 2 (Zenodo 13273331) |
| `WILLOW_ROOT` | Google Willow, `google_105Q_surface_code_d3_d5_d7` (Zenodo 13273331) |
| `SYC_ZIP` | Google Sycamore 2022, `google_qec3v5_experiment_data.zip` (Zenodo 6804040) |
| `BOSTON_ROOT` | ibm_boston, converted |
| `LT_DATA`, `LANGE_REPO` | folder with `ibm_berlin/` (Zenodo 23335425), clone of the Lange et al. repository |

The learned models of the tests are in `gfit4/` (72 qubits), `wfit3/`, `wfit5/` and `wfit7/` (Willow), `sfit/` (Sycamore) and `berlin/` (ibm_berlin). The answers of the ibm_berlin test, shot by shot, are in `results/ibm_berlin_leaktrack_llr.npz`, those of GNN-RNN in `results/ibm_berlin_gnnrnn_wrong.npz`.
