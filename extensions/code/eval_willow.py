"""eval_willow.py: LeakFlag + belief-matching on Google's Willow hardware shots, against Google's own decoders.

Prior for both belief-matching runs: Google's RL-optimized detector error model (correlated-matching pathway).
Compared shot for shot with Google's predictions: correlated matching, Harmony and Libra, all with that prior.
Shots per experiment (50 000 each):
    [0, 2000)       10-cycle runs only: noise-scale calibration for training (willow_sim.py)
    [2000, 4000)    10- and 30-cycle runs of four patches: picking rho and the gate (--tune 1)
    [5000, 15000)   test, scored once: every patch, both bases, 10, 30 and 50 cycles
The 13-cycle runs are never used here: Google tuned its RL prior on them.
usage: python eval_willow.py --ckpt ../work/models/lfw1.pt --tag lfw1 --tune 1
"""
import os, json, time, argparse
import multiprocessing as mp
import numpy as np, torch
from common import OUT, wilson
from gennet import CodeGraph
from leakflag import QubitGraph, load as load_net
from leak_bm import LeakBM
from willow_io import experiments, load, google

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--tune", type=int, default=0); ap.add_argument("--procs", type=int, default=4)
ap.add_argument("--cycles", type=int, nargs="+", default=[10, 30, 50]); ap.add_argument("--d", type=int, nargs="+", default=[3, 5, 7])
a = ap.parse_args(); torch.set_num_threads(4)
net, _ = load_net(a.ckpt); TH = 0.05
PRIOR = "correlated_matching_decoder_with_rl_optimized_prior"
GOOGLE = {"corr": PRIOR, "harmony": "harmony_decoder_with_rl_optimized_prior", "libra": "libra_decoder_with_rl_optimized_prior"}
TEST, TUNE = slice(5000, 15000), slice(2000, 4000)
G = {}


def flags(cn, D):
    g = CodeGraph(cn.detector_error_model()); qg = QubitGraph(cn, g); gt = g.tensors(); R = g.T1 - 1
    B, ism = torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure)
    out = np.zeros((len(D), len(qg.qubits), R), np.float32); bs = max(8, 20000 // (g.nc * g.T1))
    with torch.no_grad():
        for s in range(0, len(D), bs): out[s:s + bs] = torch.sigmoid(net(torch.from_numpy(g.featurize(D[s:s + bs])), gt, B, ism, R)).numpy()
    return out, np.array(qg.qubits)


def _dec(args):
    lo, hi, rho, gate, use = args
    if not use: return lo, G["bm"].decode_flags(G["D"][lo:hi])
    return lo, G["bm"].decode_flags(G["D"][lo:hi], G["PI"][lo:hi], G["qs"], rho, TH, gate)


def decode(bm, D, PI, qs, rho, gate, use=True, base=None):
    """base: plain belief-matching predictions. With a gate, shots whose top flag is below it decode exactly as plain
    belief-matching, so only the other shots are decoded again."""
    if use and base is not None and gate > 0:
        idx = np.nonzero(PI.max((1, 2)) > gate)[0]; pred = base.copy()
        if len(idx): pred[idx] = decode(bm, D[idx], PI[idx], qs, rho, gate)
        return pred
    torch.set_num_threads(1); G.update(bm=bm, D=D, PI=PI, qs=qs); pred = np.zeros(len(D), bool)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for lo, p in pool.imap_unordered(_dec, [(lo, min(len(D), lo + 200), rho, gate, use) for lo in range(0, len(D), 200)]): pred[lo:lo + len(p)] = p
    torch.set_num_threads(4); return pred


def setup(e, sl):
    ci, cn, D, O = load(e["path"]); D, O = D[sl], O[sl]
    _, dem = google(e["path"], PRIOR)
    return cn, D, O, LeakBM(cn, dem=dem)


cfg_path = f"{OUT}/willow_cfg_{a.tag}.json"
if a.tune:
    grid = [(r, g) for r in (0.08, 0.15, 0.3) for g in (0.0, 0.3, 0.5)]; score = {k: 0.0 for k in grid}
    tune = [e for e in experiments(cycles=10) + experiments(cycles=30) if e["patch"] in ("d3_at_q6_7", "d3_at_q4_9", "d5_at_q4_7", "d5_at_q6_9")]
    for e in tune:
        cn, D, O, bm = setup(e, TUNE); PI, qs = flags(cn, D)
        bp = decode(bm, D, PI, qs, 0, 0, use=False); base = (bp != O).sum()
        for k in grid: score[k] += np.log(((decode(bm, D, PI, qs, *k, base=bp) != O).sum() + 1) / (base + 1))
        print("tune", e["patch"], e["basis"], e["rounds"], "BM", base, {f"{r}/{g}": round(v, 3) for (r, g), v in score.items()}, flush=True)
    best = min(score, key=score.get)
    json.dump(dict(rho=best[0], gate=best[1], thresh=TH, scores={f"{r}/{g}": v for (r, g), v in score.items()}), open(cfg_path, "w"), indent=1)
    print("chosen", best, flush=True)
cfg = json.load(open(cfg_path))
out_path = f"{OUT}/willow_test_{a.tag}.json"; res = json.load(open(out_path)) if os.path.exists(out_path) else {}
for e in sorted(experiments(), key=lambda e: (e["distance"], e["rounds"], e["patch"], e["basis"])):
    if e["rounds"] not in a.cycles or e["distance"] not in a.d: continue
    key = f"{e['patch']}_{e['basis']}_r{e['rounds']}"
    if key in res: continue
    t0 = time.time(); cn, D, O, bm = setup(e, TEST); PI, qs = flags(cn, D)
    bp = decode(bm, D, PI, qs, 0, 0, use=False)
    f = {"bm": bp != O, "lbm": decode(bm, D, PI, qs, cfg["rho"], cfg["gate"], base=bp) != O}
    for k, pw in GOOGLE.items(): f[k] = google(e["path"], pw)[0][TEST] != O
    r = dict(patch=e["patch"], basis=e["basis"], rounds=e["rounds"], d=e["distance"], shots=len(O), max_flag_mean=float(PI.max((1, 2)).mean()))
    for k, v in f.items(): r[k] = dict(fails=int(v.sum()), ci=wilson(int(v.sum()), len(O)), fail_idx=np.nonzero(v)[0].tolist())
    res[key] = r; json.dump(res, open(out_path, "w"))
    print(key, " ".join(f"{k} {v.mean():.4f}" for k, v in f.items()), f"({time.time() - t0:.0f}s)", flush=True)
