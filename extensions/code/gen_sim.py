"""gen_sim.py: simulated stability runs with data-qubit leakage, stored in the same format as the hardware runs.

Circuit: the d = 3 X-type stability circuit of Lange et al. with uniform circuit-level depolarising noise p.
Leakage (the simulator of code/sim/leakage_sim.py): each data qubit leaks with probability p_L per round, stays
leaked for a geometric time of mean tau rounds, flips each adjacent check outcome with probability 1/2 per round
while leaked, gets a random Pauli on return. Output per run <root>/T<T>_pL<p_L>/:
    detection_events.b8, logical_flips.b8, error_model.dem (the exact leak-free circuit model), leak.npy (packed truth)
usage: python gen_sim.py [--p 6e-3] [--tau 20] [--shots 100000]      (root = data/sim_stab)
"""
import os, argparse, numpy as np, stim
from common import paths
from gnnrnn import circuits
from gen_leaky import GenLeakyCircuit

ap = argparse.ArgumentParser(); ap.add_argument("--p", type=float, default=6e-3); ap.add_argument("--tau", type=float, default=20)
ap.add_argument("--shots", type=int, default=100000); ap.add_argument("--Ts", type=int, nargs="*", default=[5, 10, 20, 50, 100])
ap.add_argument("--pLs", type=float, nargs="*", default=[0, 5e-4, 2e-3, 5e-3]); ap.add_argument("--root", default=os.path.join(paths.DATA, "sim_stab"))
a = ap.parse_args()
for T in a.Ts:
    lc = GenLeakyCircuit(circuits.stability_circuit(T, a.p))
    for j, pL in enumerate(a.pLs):
        d = f"{a.root}/T{T}_pL{pL:g}"; os.makedirs(d, exist_ok=True)
        dets, obs, L = lc.sample(a.shots, pL, a.tau, seed=1000 * T + j)
        stim.write_shot_data_file(data=dets, path=f"{d}/detection_events.b8", format="b8", num_detectors=dets.shape[1])
        stim.write_shot_data_file(data=obs, path=f"{d}/logical_flips.b8", format="b8", num_observables=1)
        lc.base.detector_error_model(decompose_errors=True).to_file(f"{d}/error_model.dem")
        np.save(f"{d}/leak.npy", np.packbits(L.astype(bool), axis=None)); np.save(f"{d}/leak_shape.npy", np.array(L.shape))
        print(d, "det frac", dets.mean().round(3), "leaked", L.mean().round(4), flush=True)
