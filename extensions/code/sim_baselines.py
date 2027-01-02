"""sim_baselines.py: matching-based leakage decoders on the simulated runs (test split only).

    oracle   MWPM with per-shot soft weights from the TRUE leakage record (upper bound for any "flag + matching" scheme)
    tracker  MWPM with soft weights from the label-free HMM tracker of code/tracker/xa_tracker.py, given the true
             leakage parameters (its best case)
Hard decisions are stored as logits of +-10 in <EXT_OUT>/<run>/<name>_logit.npy (NaN outside the test split) so that
benchmark.py reads them like any other decoder.
usage: LT_STAB=data/sim_stab EXT_OUT=extensions/work_sim python sim_baselines.py --runs T20_pL0.002 [--tracker 1] [--procs 4]
"""
import os, argparse, numpy as np, multiprocessing as mp
from common import OUT, STAB, load_run, part_indices, T_of
from gnnrnn import circuits
from gen_leaky import GenLeakyCircuit
from leakage_sim import FlagMatcher
from xa_tracker import XATracker

ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--tracker", type=int, default=0)
ap.add_argument("--procs", type=int, default=2); ap.add_argument("--p", type=float, default=6e-3); ap.add_argument("--tau", type=float, default=20)
a = ap.parse_args(); G = {}


def _dec(args):
    lo, pl, pr = args
    return lo, G["fm"].decode_with_posteriors(G["d"][lo:lo + len(pl)], pl, pr, None, thresh=0.02)[:, 0]


def _post(args):
    lo, hi = args; pl, pr, pf = G["tr"].posteriors(G["d"][lo:hi]); return lo, pl.astype(np.float32), pr.astype(np.float32)


def decode(PL, PR, n):
    pred = np.zeros(n, bool); ch = [(lo, PL[lo:lo + 250], None if PR is None else PR[lo:lo + 250]) for lo in range(0, n, 250)]
    with mp.get_context("fork").Pool(a.procs) as pool:
        for lo, p in pool.imap_unordered(_dec, ch): pred[lo:lo + len(p)] = p
    return pred


for run in a.runs:
    T = T_of(run); pL = float(run.split("pL")[1]); dets, obs, _ = load_run(run); te = part_indices(dets, "test")
    L = np.unpackbits(np.load(f"{STAB}/{run}/leak.npy"))[:len(dets) * 7 * T].reshape(len(dets), 7, T)[te].astype(np.float32)
    lc = GenLeakyCircuit(circuits.stability_circuit(T, a.p)); G.update(fm=FlagMatcher(lc), d=dets[te])
    os.makedirs(f"{OUT}/{run}", exist_ok=True)
    def save(name, pred):
        full = np.full(len(dets), np.nan, np.float32); full[te] = np.where(pred, 10.0, -10.0)
        np.save(f"{OUT}/{run}/{name}_logit.npy", full); print(run, name, "P_fail", float((pred != obs[te]).mean()), flush=True)
    save("oracle", decode(L, None, len(te)))
    if a.tracker and pL > 0:
        tr = XATracker(lc, basis="both", explain=True); tr.set_params(pL, 1 / a.tau, 0.5); G["tr"] = tr
        n = len(te); PL = np.zeros((n, 7, T), np.float32); PR = np.zeros_like(PL)
        with mp.get_context("fork").Pool(a.procs) as pool:
            for lo, pl, pr in pool.imap_unordered(_post, [(lo, min(n, lo + 250)) for lo in range(0, n, 250)]): PL[lo:lo + len(pl)] = pl; PR[lo:lo + len(pl)] = pr
        save("tracker", decode(PL, PR, n))
