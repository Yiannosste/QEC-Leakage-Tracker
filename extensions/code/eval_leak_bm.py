"""eval_leak_bm.py: LeakFlag + belief-matching on the simulated memory test sets (same sets as eval_leak.py).

    lbm         belief-matching with BP priors raised by LeakFlag's leak probabilities (leak_bm.py)
    oracle_bm   the same with the true leakage record (pL > 0 only)
Plain belief-matching, correlated matching, BP-OSD and exact ML on these sets come from offline_baselines.py
(results/offline_memory_leak.json); the MWPM fails there and in leak_test_lf1.json agree shot for shot.
rho is picked on validation sets (seeds 3 * 10^6 + 100 + i) with --tune 1, then frozen. Fail masks go to
<EXT_OUT>/fails/lbm_<key>.npz for paired tests.
The gated variant (tag lf1g: flags used only in shots whose most confident flag exceeds 0.5, gate picked by
select_lbm.py --sets gate) reads its setting from <EXT_OUT>/lbm_cfg_lf1g.json.
usage: python eval_leak_bm.py --ckpt ../models/lf1.pt --tag lf1 [--tune 1] [--d 3 5 7] [--T 10 20 50] [--procs 4]
"""
import os, json, argparse, time
import multiprocessing as mp
import numpy as np, torch
from common import OUT, wilson
from gennet import CodeGraph
from leakflag import QubitGraph, load
from leak_bm import LeakBM
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--d", type=int, nargs="+", default=[3, 5, 7]); ap.add_argument("--T", type=int, nargs="+", default=[10, 20, 50])
ap.add_argument("--pLs", type=float, nargs="+", default=[0, 1e-3, 2e-3]); ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--tune", type=int, default=0); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--oracle", type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(4)
P, TAU, TH = 3e-3, 10.0, 0.05
net, _ = load(a.ckpt)
SETS = [(d, T, pL) for d in (3, 5, 7) for T in (10, 20, 50) for pL in (0, 1e-3, 2e-3)]
G = {}


def flag_probs(c, D):
    g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g); gt = g.tensors(); R = g.T1 - 1
    B, ism = torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure)
    out = np.zeros((len(D), len(qg.qubits), R), np.float32); bs = max(16, 20000 // (g.nc * g.T1)); nt = np.nonzero(D.any(1))[0]
    with torch.no_grad():
        for s in range(0, len(nt), bs):
            ix = nt[s:s + bs]; out[ix] = torch.sigmoid(net(torch.from_numpy(g.featurize(D[ix])), gt, B, ism, R)).numpy()
    return out, np.array(qg.qubits)


def _dec(args):
    lo, hi, rho = args
    return lo, G["bm"].decode_flags(G["D"][lo:hi], G["PI"][lo:hi], G["qs"], rho, TH, G.get("gate", 0.0))


def decode(c, D, PI, qs, rho):
    torch.set_num_threads(1)
    G.update(bm=LeakBM(c), D=D, PI=PI, qs=qs); pred = np.zeros(len(D), bool)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for lo, p in pool.imap_unordered(_dec, [(lo, min(len(D), lo + 250), rho) for lo in range(0, len(D), 250)]): pred[lo:lo + len(p)] = p
    torch.set_num_threads(4); return pred


cfg_path = f"{OUT}/lbm_cfg_{a.tag}.json"
if a.tune:
    grid = (0.08, 0.15, 0.25); score = {r: 0.0 for r in grid}
    for i, (d, T, pL) in enumerate([(3, 10, 1e-3), (3, 10, 0), (5, 10, 2e-3), (5, 10, 0), (5, 20, 1e-3)]):
        c = memory_circuit(d, T, P); D, O, _ = LeakySampler(c).sample(3000, pL, TAU, seed=3 * 10**6 + 100 + i, legacy=True); O = O[:, 0]
        PI, qs = flag_probs(c, D)
        for r in grid: score[r] += np.log((decode(c, D, PI, qs, r) != O).mean() + 1e-4)
        print(f"tune d{d} T{T} pL{pL:g}:", {r: round(v, 3) for r, v in score.items()}, flush=True)
    best = min(score, key=score.get); json.dump(dict(rho=best, thresh=TH, scores={str(k): v for k, v in score.items()}), open(cfg_path, "w"), indent=1)
    print("chosen rho", best, flush=True)
cfg = json.load(open(cfg_path)); rho = cfg["rho"]; G["gate"] = cfg.get("gate", 0.0)   # gate: see leak_bm.decode_flags
out_path = f"{OUT}/lbm_test_{a.tag}.json"; res = json.load(open(out_path)) if os.path.exists(out_path) else {}
os.makedirs(f"{OUT}/fails", exist_ok=True)
for i, (d, T, pL) in enumerate(SETS):
    if d not in a.d or T not in a.T or pL not in a.pLs: continue
    key = f"d{d}_T{T}_pL{pL:g}"
    if key in res: continue
    t0 = time.time(); c = memory_circuit(d, T, P)
    D, O, L = LeakySampler(c).sample(a.n, pL, TAU, seed=2 * 10**6 + i, legacy=True); O = O[:, 0]
    PI, qs = flag_probs(c, D); f = {"lbm": decode(c, D, PI, qs, rho) != O}
    if pL > 0 and a.oracle:
        gate = G["gate"]; G["gate"] = 0.0
        f["oracle_bm"] = decode(c, D, L.astype(np.float32), np.arange(c.num_qubits), 0.25) != O; G["gate"] = gate
    np.savez_compressed(f"{OUT}/fails/lbm_{a.tag}_{key}.npz", **f)
    r = dict(d=d, T=T, pL=pL, shots=len(O), rho=rho, gate=G["gate"])
    for k2, v in f.items(): r[k2] = dict(fails=int(v.sum()), ci=wilson(int(v.sum()), len(O)), fail_idx=np.nonzero(v)[0].tolist())
    res[key] = r; json.dump(res, open(out_path, "w"))
    print(f"{key}: LeakFlag+BM {f['lbm'].mean():.4f}" + (f"  oracle BM {f['oracle_bm'].mean():.4f}" if "oracle_bm" in f else "") + f" ({time.time() - t0:.0f}s)", flush=True)
