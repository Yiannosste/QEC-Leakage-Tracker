"""select_lbm.py: choose the LeakFlag model, rho and flag threshold for belief-matching on validation sets only.

Validation sets: seeds 3 * 10^6 + 300 + i (--sets gate: 3 * 10^6 + 400 + i), never used for training or testing. Score: mean log failure rate over
the sets, so no set dominates. Writes <EXT_OUT>/lbm_select.json; the chosen setting is then scored once on the
test sets with eval_leak_bm.py.
usage: python select_lbm.py --ckpts ../models/lf1.pt ../work/models/lf2.pt
"""
import os, json, argparse, itertools
import multiprocessing as mp
import numpy as np, torch
from common import OUT
from gennet import CodeGraph
from leakflag import QubitGraph, load
from leak_bm import LeakBM
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--procs", type=int, default=4); ap.add_argument("--gates", type=float, nargs="+", default=[0.0])
ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.15, 0.25]); ap.add_argument("--ths", type=float, nargs="+", default=[0.05, 0.2, 0.4])
ap.add_argument("--sets", default="small"); ap.add_argument("--out", default="lbm_select.json"); a = ap.parse_args()
SETS = [(3, 10, 0), (3, 10, 1e-3), (3, 10, 2e-3), (5, 10, 0), (5, 10, 1e-3), (5, 10, 2e-3), (5, 20, 0), (5, 20, 1e-3)]
if a.sets == "gate": SETS = [(3, 10, 0), (3, 10, 1e-3), (5, 10, 0), (5, 10, 1e-3), (5, 10, 2e-3), (5, 20, 0), (7, 10, 0), (7, 10, 1e-3)]
GRID = list(itertools.product(a.rhos, a.ths, a.gates))
G = {}


def _dec(args):
    lo, hi, rho, th, gate = args
    return lo, G["bm"].decode_flags(G["D"][lo:hi], G["PI"][lo:hi], G["qs"], rho, th, gate)


nets = {p: load(p)[0] for p in a.ckpts}
score = {(p, r, t, gt_): 0.0 for p in a.ckpts for r, t, gt_ in GRID}; table = {}
for i, (d, T, pL) in enumerate(SETS):
    c = memory_circuit(d, T, 3e-3); D, O, _ = LeakySampler(c).sample(a.n, pL, 10.0, seed=3 * 10**6 + (400 if a.sets == 'gate' else 300) + i, legacy=True); O = O[:, 0]
    g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g); gt = g.tensors(); G.update(bm=LeakBM(c), D=D, qs=np.array(qg.qubits))
    for p, net in nets.items():
        torch.set_num_threads(4)
        with torch.no_grad():
            G["PI"] = torch.sigmoid(net(torch.from_numpy(g.featurize(D)), gt, torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure), T)).numpy()
        torch.set_num_threads(1)
        for r, t, gt_ in GRID:
            pred = np.zeros(len(D), bool)
            with mp.get_context("fork").Pool(a.procs) as pool:
                for lo, pr in pool.imap_unordered(_dec, [(lo, min(len(D), lo + 250), r, t, gt_) for lo in range(0, len(D), 250)]): pred[lo:lo + len(pr)] = pr
            f = float((pred != O).mean()); score[p, r, t, gt_] += np.log(f + 1e-4); table[f"d{d}_T{T}_pL{pL:g}|{os.path.basename(p)}|{r}|{t}|{gt_}"] = f
    print(f"d{d} T{T} pL{pL:g}: " + " ".join(f"{os.path.basename(p)[:3]}/{r}/{t}/{gt_}:{table[f'd{d}_T{T}_pL{pL:g}|{os.path.basename(p)}|{r}|{t}|{gt_}']:.4f}"
                                            for p in a.ckpts for r, t, gt_ in GRID), flush=True)
best = min(score, key=score.get)
json.dump(dict(best=dict(ckpt=best[0], rho=best[1], thresh=best[2], gate=best[3]), score={"|".join(map(str, k)): v for k, v in score.items()}, table=table),
          open(f"{OUT}/{a.out}", "w"), indent=1)
print("best", best, flush=True)
