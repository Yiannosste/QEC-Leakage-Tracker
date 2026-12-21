"""train_lml.py: learn the noise model of one ibm_berlin stability run through the exact ML decoder.

Start: the train-refit p_ij DEM (offline_baselines.refit_dem). Loss: cross-entropy of the logical label given the
syndrome, computed exactly by learned_ml.LearnedML, on train shots. Selection: val failures (ties: val CE).
Output: <OUT>/<run>/lml_<tag>.pt (state dict) and lml_<tag>_logit.npy (val logits; test only with --test).
"""
import os, sys, json, time, argparse
import numpy as np, torch, stim
import torch.nn.functional as F
from common import paths, RUNS, OUT, load_run, part_indices, patch_layout
from offline_baselines import refit_dem, decompose_like
from learned_ml import LearnedML

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=RUNS)
ap.add_argument("--tag", default="k1")
ap.add_argument("--patch", default="stability_d3")
ap.add_argument("--zonly", action="store_true", help="memory runs: exact ML on the Z detectors only (marginal model)")
ap.add_argument("--K", type=int, default=1)
ap.add_argument("--groups", default="one", choices=["one", "size", "stab"])
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--l2", type=float, default=0.0, help="pull of theta towards its p_ij start, per shot")
ap.add_argument("--ntrain", type=int, default=0, help="cap on train shots (0: all)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
torch.set_num_threads(a.threads)


def evaluate(m, x, y, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(m(torch.from_numpy(x[i:i + bs])))
    lg = torch.cat(out)
    ce = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(y).double()).item()
    return lg.numpy(), int(((lg.numpy() > 0) != y).sum()), ce


summary = {}
for run in a.runs:
    t0 = time.time()
    dets, obs, dem = load_run(run, a.patch)
    od = f"{OUT}/{run}" if a.patch == "stability_d3" else f"{OUT}/{a.patch}/{run}"
    os.makedirs(od, exist_ok=True)
    path = f"{od}/dem_train.dem"
    if not os.path.exists(path):
        dtr = refit_dem(dem, dets[part_indices(dets, "train")])
        (decompose_like(dtr, run) if a.patch == "stability_d3" else dtr).to_file(path)
    dt = stim.DetectorErrorModel.from_file(path)
    lay = patch_layout(a.patch, run)
    rounds = lay[:, 1]
    from ml_sweep import dem_errors
    model_errs = dem_errors(dt)
    split_dets = dets
    if a.zonly:
        from learned_ml import project_errs
        sys.path.insert(0, paths.GNNRNN_REPO); from gnnrnn.data import IBM_PATCHES
        keep = np.array([s not in IBM_PATCHES[a.patch][1] for s in lay[:, 0]])
        model_errs, kept = project_errs(model_errs, keep)
        dt, rounds, dets = model_errs, rounds[kept], dets[:, kept]
    g, ng = (None, 1) if a.groups == "one" else ([min(len(d), 4) - 1 for d, _, _ in model_errs], 4)
    m = LearnedML(dt, rounds, K=a.K, groups=g, n_groups=ng)
    th0 = m.theta.detach().clone()
    tr, va = part_indices(split_dets, "train"), part_indices(split_dets, "val")
    tr = tr[dets[tr].any(1)]                    # trivial shots carry no gradient signal worth the time
    va_nt = va[dets[va].any(1)]
    if a.ntrain:
        tr = np.random.default_rng(0).choice(tr, min(a.ntrain, len(tr)), replace=False)
    xv, yv = dets[va_nt], obs[va_nt]
    triv_err = int(obs[va[~dets[va].any(1)]].sum())   # trivial val shots: always "no flip"
    _, e0, c0 = evaluate(m, xv, yv)
    hist = [dict(epoch=0, val_err=e0 + triv_err, val_ce=c0)]
    print(f"{run}: width {m.width}, {len(m.errs)} mechanisms, train {len(tr)}, start val err {e0 + triv_err} ce {c0:.4f}",
          flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    best = (e0, c0); best_state = {k: v.clone() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(1)
    steps = a.epochs * (len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            b = perm[i:i + a.bs]
            lg = m(torch.from_numpy(dets[b]))
            loss = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(obs[b]).double())
            if a.l2:
                loss = loss + a.l2 * ((m.theta - th0) ** 2).sum() / len(tr)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        _, e, c = evaluate(m, xv, yv)
        hist.append(dict(epoch=ep, val_err=e + triv_err, val_ce=c))
        print(f"  ep {ep}: val err {e + triv_err} ce {c:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if (e, c) < best:
            best = (e, c); best_state = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    torch.save(best_state, f"{od}/lml_{a.tag}.pt")
    logit = np.zeros(len(dets))
    parts = ["val", "test"] if a.test else ["val"]
    for p in parts:
        idx = part_indices(split_dets, p); nz = idx[dets[idx].any(1)]
        logit[idx] = -8.0
        logit[nz] = evaluate(m, dets[nz], obs[nz])[0]
    np.save(f"{od}/lml_{a.tag}_logit.npy", logit)
    summary[run] = dict(start=e0 + triv_err, best=best[0] + triv_err, hist=hist, secs=time.time() - t0)
    json.dump(summary, open(f"{OUT}/lml_{a.patch}_{a.tag}_summary.json", "w"), indent=1)
    print(f"{run}: val err {e0 + triv_err} -> {best[0] + triv_err}", flush=True)
