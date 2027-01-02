"""sim_offline.py: the offline baselines on the shared simulated leakage test sets (leaky_sampler.py).

Sets: index i over [(d, T, pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)], 20 000 shots,
seed 2*10**6 + i, rotated memory_z with p = 3e-3, tau = 10. Decoders get the leak-free circuit DEM (they do not
know about leakage). Writes per-shot fail masks to <EXT_OUT>/sim_mem/set<i>_<name>_fail.npy and a JSON summary.
"""
import os, sys, json, time, argparse
import numpy as np, torch
from common import OUT, REPO
from leaky_sampler import LeakySampler, memory_circuit
from offline_baselines import decoders

SETS = [(d, T, pL) for d in (3, 5, 7) for T in (10, 20, 50) for pL in (0, 1e-3, 2e-3)]
ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="*", type=int, default=list(range(9)))
ap.add_argument("--names", nargs="*", default=["mwpm_tr", "corr_tr", "bm_tr", "bposd_tr", "ml_tr"])
ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads)
od = f"{OUT}/sim_mem"; os.makedirs(od, exist_ok=True)
summ_path = f"{REPO}/extensions/results/sim_mem_offline.json"
summ = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
for i in a.sets:
    d, T, pL = SETS[i]; c = memory_circuit(d, T, 3e-3)
    dets, obs, _ = LeakySampler(c).sample(20000, pL, 10.0, seed=2 * 10**6 + i, legacy=True); obs = np.asarray(obs).reshape(len(dets), -1)[:, 0]
    dem = c.detector_error_model(decompose_errors=True)
    names = [n for n in a.names if not (n == "ml_tr" and d > 3)]
    key = f"set{i}_d{d}_T{T}_pL{pL}"
    names = [n for n in names if not os.path.exists(f"{od}/set{i}_{n.replace('_tr', '')}_fail.npy")]   # resumable, safe with parallel jobs
    for name, fn in decoders(dem, names).items():
        t = time.time(); fail = (fn(dets) > 0) != obs
        np.save(f"{od}/set{i}_{name.replace('_tr', '')}_fail.npy", fail)
        summ = json.load(open(summ_path)) if os.path.exists(summ_path) else {}                     # re-read: another job may have written
        summ.setdefault(f"set{i}_d{d}_T{T}_pL{pL}", {})[name.replace("_tr", "")] = dict(pfail=float(fail.mean()), fails=int(fail.sum()))
        print(f"set {i} d={d} T={T} pL={pL} {name}: P_fail {fail.mean():.4f} ({time.time() - t:.0f} s)", flush=True)
        json.dump(summ, open(summ_path, "w"), indent=1)

# Same numbers in the key format of eval_leak.py (d{d}_T{T}_pL{pL}), with the failing shot indices,
# so any pair of decoders on these sets can be compared with a paired test.
exp = {}
for i, (d, T, pL) in enumerate(SETS):
    for name in ["mwpm", "corr", "bm", "bposd", "ml"]:
        f = f"{od}/set{i}_{name}_fail.npy"
        if not os.path.exists(f): continue
        fail = np.load(f); e = exp.setdefault(f"d{d}_T{T}_pL{pL}", dict(d=d, T=T, pL=pL, shots=len(fail)))
        e[name] = dict(fails=int(fail.sum()), pfail=float(fail.mean()), fail_idx=np.nonzero(fail)[0].tolist())
json.dump(exp, open(f"{REPO}/extensions/results/offline_memory_leak.json", "w"))
