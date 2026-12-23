"""paired_gnnrnn.py: Lange et al.'s released memory models on the same test shots as my decoder, shot by shot.

1. Runs ibm_memory_<patch>.pt on the test split and checks that it reproduces the error rate they published.
2. Pairs its errors with the saved test predictions of my decoder (uml_<tag>_logit.npy). Nothing of mine is run again.
3. Exact McNemar test per run and pooled: b = only GNN-RNN wrong, c = only mine wrong.

For memory_d3 seed 0 the errors come from results/uml_memory_d3_u1_test_wrong.npz if the logits are not here.
Output: <OUT>/<patch>/<run>/gnn_test_wrong.npy, <OUT>/paired_<patch>.json
usage: python paired_gnnrnn.py --patch memory_d5_q85 --tags z1 z1s1 [--runs T5 ...] [--threads 4]
"""
import os, sys, json, time, argparse
import numpy as np, torch
from scipy.stats import binomtest
from common import OUT, REPO, load_run, split, part_indices, T_of, paths
if not hasattr(torch.jit, "script"):                         # newest torch dropped it, torch_geometric still asks for it
    torch.jit.script = lambda f, *x, **k: f
from gnnrnn import model as gm
from gnnrnn.data import Layout, _ibm_coords, IBM_PATCHES

ap = argparse.ArgumentParser()
ap.add_argument("--patch", required=True)
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--runs", nargs="*", default=["T5", "T10", "T20", "T30", "T50"])
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)


def gnn_wrong(net, run, dets, obs):
    """Errors of the GNN-RNN on the test shots, in part_indices order. Shots without events: "no flip"."""
    f = f"{OUT}/{a.patch}/{run}/gnn_test_wrong.npy"
    if os.path.exists(f):
        return np.load(f)
    anc, xt = IBM_PATCHES[a.patch]; T = T_of(run); d = int(a.patch.split("_d")[1][0])
    tiling = [2] if d == 5 else ()
    lay = Layout(_ibm_coords(anc, xt, T, rotate=bool(tiling)), tiling, d)
    pred = np.zeros(len(dets), bool); nt = split(dets, "test")[0]; bs = max(64, 5000 // T)
    with torch.no_grad():
        for i in range(0, len(nt), bs):
            ix = nt[i:i + bs]
            pred[ix] = net(lay.graphs(dets[ix]), len(ix), lay.n_windows)[:, 0].numpy() > 0
    te = part_indices(dets, "test"); w = pred[te] != obs[te]
    os.makedirs(os.path.dirname(f), exist_ok=True); np.save(f, w)
    return w


def my_wrong(run, tag, te, obs):
    f = f"{OUT}/{a.patch}/{run}/uml_{tag}_logit.npy"
    if os.path.exists(f):
        return (np.load(f)[te] > 0) != obs[te]
    z = np.load(f"{REPO}/extensions/results/uml_memory_d3_u1_test_wrong.npz")
    assert tag == "u1", f"{f} not found"
    return np.unpackbits(z[f"{a.patch}_{run}"])[:len(te)].astype(bool)


def paired(g, m):
    b, c = int((g & ~m).sum()), int((~g & m).sum())
    return dict(shots=len(g), gnnrnn=int(g.sum()), mine=int(m.sum()), only_gnnrnn_wrong=b, only_mine_wrong=c,
                p=float(binomtest(c, b + c, 0.5).pvalue) if b + c else 1.0, z=(b - c) / max(1, b + c) ** 0.5)


net = gm.load(f"{paths.GNNRNN_REPO}/models/ibm_{a.patch}.pt"); net.eval()
ship = {r["rounds"]: r for r in json.load(open(f"{paths.GNNRNN_REPO}/results/ibm_{a.patch}.json")) if r["decoder"] == "nn"}
out, G, M = {}, [], {t: [] for t in a.tags}
for run in a.runs:
    t0 = time.time(); dets, obs, _ = load_run(run, a.patch); te = part_indices(dets, "test")
    g = gnn_wrong(net, run, dets, obs); s = ship[T_of(run)]
    ok = abs(int(g.sum()) - s["p_L"] * s["shots"]) <= 2          # a few logits may sit at zero; CPU and GPU round differently
    print(f"{run}: GNN-RNN {int(g.sum())}/{len(te)}, published {s['p_L'] * s['shots']:.0f}/{s['shots']} "
          f"{'OK' if ok else 'MISMATCH'} ({time.time() - t0:.0f} s)", flush=True)
    G.append(g)
    for t in a.tags:
        m = my_wrong(run, t, te, obs); M[t].append(m)
        out[f"{run}_{t}"] = dict(paired(g, m), published_ok=ok)
for t in a.tags:
    out[f"all_{t}"] = paired(np.concatenate(G), np.concatenate(M[t]))
json.dump(out, open(f"{OUT}/paired_{a.patch}.json", "w"), indent=1)
print(json.dumps(out))
