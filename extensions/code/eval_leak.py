"""eval_leak.py: leakage-aware matching on the simulated memory test sets (same sets as eval_gen.py).

    mwpm      plain MWPM, exact leak-free error model
    lflag     MWPM with edges reweighted by LeakFlag's leak probabilities (leakflag.py)
    oracle    MWPM with edges reweighted by the TRUE leakage record (bound for any flag + matching decoder)
rho and the threshold of lflag are chosen on validation sets (seeds 3 * 10^6 + i) with --tune 1, then frozen.
Per-shot fail masks are saved so that any two decoders can be compared with a paired test.
usage: python eval_leak.py --ckpt ../work/models/lf1.pt --tag lf1 [--tune 1] [--d 3 5 7] [--T 10 20 50]
"""
import os, json, argparse, time
import multiprocessing as mp
import numpy as np, torch
from common import OUT, wilson, mcnemar
from gennet import CodeGraph
from leakflag import QubitGraph, load
from leak_matching import QubitEdgeMap, ReweightMatcher
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--d", type=int, nargs="+", default=[3, 5, 7]); ap.add_argument("--T", type=int, nargs="+", default=[10, 20, 50])
ap.add_argument("--pLs", type=float, nargs="+", default=[0, 1e-3, 2e-3]); ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--tune", type=int, default=0); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--oracle", type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads)
P, TAU = 3e-3, 10.0
net, ck = load(a.ckpt)
SETS = [(d, T, pL) for d in (3, 5, 7) for T in (10, 20, 50) for pL in (0, 1e-3, 2e-3)]
G = {}


def flag_probs(c, D):
    g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g); gt = g.tensors()
    B, ism = torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure); R = g.T1 - 1
    out = np.zeros((len(D), len(qg.qubits), R), np.float32); bs = max(16, 20000 // (g.nc * g.T1))
    nt = np.nonzero(D.any(1))[0]
    with torch.no_grad():
        for s in range(0, len(nt), bs):
            ix = nt[s:s + bs]; out[ix] = torch.sigmoid(net(torch.from_numpy(g.featurize(D[ix])), gt, B, ism, R)).numpy()
    return out, np.array(qg.qubits)


def _dec(args):
    lo, hi, rho, th = args
    return lo, G["rm"].decode(G["D"][lo:hi], G["PI"][lo:hi], G["qs"], rho=rho, thresh=th)


def decode(c, D, PI, qs, rho, th):
    G.update(rm=ReweightMatcher(QubitEdgeMap(c)), D=D, PI=PI, qs=qs); pred = np.zeros(len(D), bool)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for lo, p in pool.imap_unordered(_dec, [(lo, min(len(D), lo + 500), rho, th) for lo in range(0, len(D), 500)]): pred[lo:lo + len(p)] = p
    return pred


cfg_path = f"{OUT}/leak_cfg_{a.tag}.json"
if a.tune:
    grid = [(rho, th) for rho in (0.15, 0.25, 0.35, 0.5) for th in (0.02, 0.1, 0.3)]
    score = {k: 0.0 for k in grid}
    for i, (d, T, pL) in enumerate([(3, 10, 1e-3), (5, 10, 1e-3), (5, 10, 2e-3), (5, 20, 2e-3), (5, 10, 0)]):
        c = memory_circuit(d, T, P); D, O, L = LeakySampler(c).sample(5000, pL, TAU, seed=3 * 10**6 + i, legacy=True); O = O[:, 0]
        PI, qs = flag_probs(c, D)
        for k in grid:
            f = (decode(c, D, PI, qs, *k) != O).mean(); score[k] += np.log(f + 1e-4)
        print(f"tune d{d} T{T} pL{pL:g} done", flush=True)
    best = min(score, key=score.get); json.dump(dict(rho=best[0], thresh=best[1], scores={str(k): v for k, v in score.items()}), open(cfg_path, "w"), indent=1)
    print("chosen", best, flush=True)
cfg = json.load(open(cfg_path))
out_path = f"{OUT}/leak_test_{a.tag}.json"; res = json.load(open(out_path)) if os.path.exists(out_path) else {}
os.makedirs(f"{OUT}/fails", exist_ok=True)
for i, (d, T, pL) in enumerate(SETS):
    if d not in a.d or T not in a.T or pL not in a.pLs: continue
    key = f"d{d}_T{T}_pL{pL:g}"
    if key in res: continue
    t0 = time.time(); c = memory_circuit(d, T, P)
    D, O, L = LeakySampler(c).sample(a.n, pL, TAU, seed=2 * 10**6 + i, legacy=True); O = O[:, 0]
    qm = QubitEdgeMap(c); f = {"mwpm": qm.m.decode_batch(D)[:, 0].astype(bool) != O}
    PI, qs = flag_probs(c, D); f["lflag"] = decode(c, D, PI, qs, cfg["rho"], cfg["thresh"]) != O
    if pL > 0 and a.oracle: f["oracle"] = decode(c, D, L.astype(np.float32), np.arange(c.num_qubits), 0.25, 0.05) != O
    np.savez_compressed(f"{OUT}/fails/{a.tag}_{key}.npz", **f)
    r = dict(d=d, T=T, pL=pL, shots=len(O))
    for k2, v in f.items(): r[k2] = dict(fails=int(v.sum()), ci=wilson(int(v.sum()), len(O)))
    b, cc, pv = mcnemar(f["lflag"], f["mwpm"]); r["lflag_vs_mwpm"] = dict(only_lflag_right=b, only_mwpm_right=cc, p=pv)
    res[key] = r; json.dump(res, open(out_path, "w"), indent=1)
    print(f"{key}: MWPM {f['mwpm'].mean():.4f}  LeakFlag {f['lflag'].mean():.4f}" + (f"  oracle {f['oracle'].mean():.4f}" if "oracle" in f else "") +
          f"  p={pv:.1e} ({time.time() - t0:.0f}s)", flush=True)
