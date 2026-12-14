"""eval_gnnrnn.py: per-shot logits of Lange et al.'s released ibm_stability_d3.pt on every shot of a run.

Saves <EXT_OUT>/<run>/gnn_logit.npy (float32, file order; shots without detection events get -inf = "no flip";
only the val and test shots are evaluated, train shots are NaN).
Then checks that on their test split we reproduce the P_fail they ship in results/ibm_stability_d3.json.
usage: python eval_gnnrnn.py [run ...]
"""
import os, sys, json, time
import numpy as np, torch
from common import RUNS, OUT, load_run, split, T_of, paths  # noqa
from gnnrnn import model as gm
from gnnrnn.data import Layout, _ibm_coords, IBM_PATCHES

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
MODEL = os.path.join(paths.GNNRNN_REPO, "models", "ibm_stability_d3.pt")


def main(runs):
    net = gm.load(MODEL); net.eval()
    ship = {str(r["rounds"]): r for r in json.load(open(os.path.join(paths.GNNRNN_REPO, "results", "ibm_stability_d3.json")))
            if r["decoder"] == "nn"}
    anc, xt = IBM_PATCHES["stability_d3"]
    for run in runs:
        out = f"{OUT}/{run}"; os.makedirs(out, exist_ok=True); f = f"{out}/gnn_logit.npy"
        dets, obs, dem = load_run(run); T = T_of(run)
        if not os.path.exists(f):
            lay = Layout(_ibm_coords(anc, xt, T), (), 3)
            logit = np.full(len(dets), -np.inf, np.float32)
            keep = np.zeros(len(dets), bool)                     # val and test shots only (train shots stay NaN)
            for part in ("val", "test"):
                for ix in split(dets, part): keep[ix] = True
            logit[~keep] = np.nan
            nt = np.nonzero(dets.any(1) & keep)[0]
            t0 = time.time(); bs = max(256, 20000 // T)
            with torch.no_grad():
                for i in range(0, len(nt), bs):
                    ix = nt[i:i + bs]
                    logit[ix] = net(lay.graphs(dets[ix]), len(ix), lay.n_windows)[:, 0].numpy()
            np.save(f, logit); print(f"{run}: {time.time() - t0:.0f}s", flush=True)
        logit = np.load(f)
        a, b = split(dets, "test"); te = np.concatenate([a, b])
        pf = float(((logit[te] > 0) != obs[te]).mean())
        key = run[1:].replace("_", "_") if "alpha" in run else str(T)
        s = ship[key]
        print(f"{run}: ours P_fail {pf:.4f} on {len(te)} | shipped {s['p_L']:.4f} on {s['shots']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or RUNS)
