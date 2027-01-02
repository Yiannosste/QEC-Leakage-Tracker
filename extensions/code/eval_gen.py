"""eval_gen.py: score GenNet and MWPM on the fixed simulated test sets (run once per final model).

Test sets: rotated memory_z (leaky_sampler.memory_circuit), d = 3, 5, 7, T = 10, 20, 50, p = 3e-3,
p_L in {0, 1e-3, 2e-3}, tau = 10, 20 000 shots each, seed 2 * 10^6 + index in the list below.
MWPM gets the exact leak-free detector error model of the circuit (its best case without leakage information).
Outputs <EXT_OUT>/gen_test_<tag>.json with fails, shots and Wilson intervals, plus an exact McNemar test per set.
usage: python eval_gen.py --ckpt work/models/g1.pt --tag g1 [--d 3 5 7] [--T 10 20 50]
"""
import os, json, argparse, time
import numpy as np, torch, pymatching
from common import OUT, wilson, mcnemar
from gennet import GenNet, CodeGraph, MatchFeatures
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--d", type=int, nargs="+", default=[3, 5, 7]); ap.add_argument("--T", type=int, nargs="+", default=[10, 20, 50])
ap.add_argument("--pLs", type=float, nargs="+", default=[0, 1e-3, 2e-3]); ap.add_argument("--p", type=float, default=3e-3)
ap.add_argument("--n", type=int, default=20000); ap.add_argument("--tau", type=float, default=10.0); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads)

ck = torch.load(a.ckpt); net = GenNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.eval()
SETS = [(d, T, pL) for d in (3, 5, 7) for T in (10, 20, 50) for pL in (0, 1e-3, 2e-3)]   # index = seed offset
out_path = f"{OUT}/gen_test_{a.tag}.json"
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
for i, (d, T, pL) in enumerate(SETS):
    if d not in a.d or T not in a.T or pL not in a.pLs: continue
    key = f"d{d}_T{T}_pL{pL:g}"
    if key in res: continue
    t0 = time.time(); c = memory_circuit(d, T, a.p)
    D, O, _ = LeakySampler(c).sample(a.n, pL, a.tau, seed=2 * 10**6 + i, legacy=True); O = O[:, 0]
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    f_mw = m.decode_batch(D)[:, 0] != O
    g = CodeGraph(c.detector_error_model()); gt = g.tensors(); pred = np.zeros(len(D), bool)
    nt = np.nonzero(D.any(1))[0]
    mf = MatchFeatures(c.detector_error_model(decompose_errors=True)) if net.cfg.get("match") else None
    bs = max(32, 40000 // (g.nc * g.T1))
    with torch.no_grad():
        for s in range(0, len(nt), bs):
            ix = nt[s:s + bs]; mm = None if mf is None else mf(D[ix])
            pred[ix] = (net(torch.from_numpy(g.featurize(D[ix], mm)), gt) > 0).numpy()
    f_nn = pred != O
    b, cc, pv = mcnemar(f_nn, f_mw)
    res[key] = dict(d=d, T=T, pL=pL, shots=len(O), gen=dict(fails=int(f_nn.sum()), ci=wilson(int(f_nn.sum()), len(O))),
                    mwpm=dict(fails=int(f_mw.sum()), ci=wilson(int(f_mw.sum()), len(O))), only_gen_right=b, only_mwpm_right=cc, p_mcnemar=pv)
    print(f"{key}: GenNet {f_nn.mean():.4f}  MWPM {f_mw.mean():.4f}  ratio {f_nn.sum() / max(f_mw.sum(), 1):.3f}  p={pv:.1e} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
