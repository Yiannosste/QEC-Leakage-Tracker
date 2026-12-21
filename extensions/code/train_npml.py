"""train_npml.py: PriorNet + exact ML (learned_ml) trained end to end on one ibm_berlin stability run.

The DEM logits start from a label-trained LearnedML (lml_<init>.pt) if it exists, else from the train p_ij DEM.
The network starts at zero output, so step 0 is exactly that decoder. Selection on val failures (ties: val CE).
Output: <OUT>/<run>/npml_<tag>.pt and npml_<tag>_logit.npy (val; test only with --test).
"""
import os, json, time, argparse
import numpy as np, torch, stim
import torch.nn.functional as F
from common import RUNS, OUT, load_run, part_indices, patch_layout, T_of
from offline_baselines import refit_dem, decompose_like
from learned_ml import LearnedML, mech_det_matrix
from prior_net import PriorNet, to_grid

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=RUNS)
ap.add_argument("--tag", default="n1")
ap.add_argument("--patch", default="stability_d3")
ap.add_argument("--init", default="k1t")
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lr_dem", type=float, default=3e-3)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--ntrain", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=0, help="steps between val checks (0: once per epoch)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0)


class NPML(torch.nn.Module):
    def __init__(self, dem, run):
        super().__init__()
        lay = patch_layout(a.patch, run)
        self.lay, self.R, self.nc = lay, T_of(run) + 1, int(lay[:, 0].max()) + 1
        self.ml = LearnedML(dem, lay[:, 1], K=1)
        self.net = PriorNet(self.nc, hidden=a.hidden)
        self.register_buffer("A", mech_det_matrix(self.ml.errs0, dem.num_detectors).to_dense())

    def forward(self, syn):
        g, m, flat = to_grid(syn, self.lay, self.nc, self.R)
        u = self.net(g, m).reshape(syn.shape[0], -1)[:, flat].double()      # [B, nd]
        return self.ml(syn, off=u @ self.A.T)


def evaluate(m, x, y, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(m(torch.from_numpy(x[i:i + bs])))
    lg = torch.cat(out)
    return lg.numpy(), int(((lg.numpy() > 0) != y).sum()), F.binary_cross_entropy_with_logits(lg, torch.from_numpy(y).double()).item()


summary = {}
for run in a.runs:
    t0 = time.time()
    dets, obs, dem = load_run(run, a.patch)
    od = f"{OUT}/{run}" if a.patch == "stability_d3" else f"{OUT}/{a.patch}/{run}"
    path = f"{od}/dem_train.dem"
    assert os.path.exists(path), "run train_lml.py first"
    m = NPML(stim.DetectorErrorModel.from_file(path), run)
    ip = f"{od}/lml_{a.init}.pt"
    if os.path.exists(ip):
        m.ml.load_state_dict({k: v for k, v in torch.load(ip).items() if k != "order"}); print("init DEM from", ip)
    tr, va = part_indices(dets, "train"), part_indices(dets, "val")
    tr = tr[dets[tr].any(1)]; va_nt = va[dets[va].any(1)]
    if a.ntrain:
        tr = np.random.default_rng(0).choice(tr, min(a.ntrain, len(tr)), replace=False)
    xv, yv = dets[va_nt], obs[va_nt]
    triv = int(obs[va[~dets[va].any(1)]].sum())
    _, e0, c0 = evaluate(m, xv, yv)
    print(f"{run}: start val err {e0 + triv} ce {c0:.4f}", flush=True)
    opt = torch.optim.AdamW([dict(params=m.net.parameters(), lr=a.lr, weight_decay=1e-4),
                             dict(params=m.ml.parameters(), lr=a.lr_dem, weight_decay=0.0)])
    steps = a.epochs * (len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr_dem], total_steps=steps, pct_start=0.05)
    best = (e0, c0); best_state = {k: v.clone() for k, v in m.state_dict().items()}
    hist, rng, step = [dict(step=0, val_err=e0 + triv, val_ce=c0)], np.random.default_rng(1), 0
    ev = a.eval_every or (len(tr) // a.bs)
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            b = perm[i:i + a.bs]
            loss = F.binary_cross_entropy_with_logits(m(torch.from_numpy(dets[b])), torch.from_numpy(obs[b]).double())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            step += 1
            if step % ev == 0:
                _, e, c = evaluate(m, xv, yv)
                hist.append(dict(step=step, val_err=e + triv, val_ce=c))
                print(f"  step {step}: val err {e + triv} ce {c:.4f} ({time.time() - t0:.0f} s)", flush=True)
                if (e, c) < best:
                    best = (e, c); best_state = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    torch.save(best_state, f"{od}/npml_{a.tag}.pt")
    logit = np.zeros(len(dets))
    for p in (["val", "test"] if a.test else ["val"]):
        idx = part_indices(dets, p); nz = idx[dets[idx].any(1)]
        logit[idx] = -8.0; logit[nz] = evaluate(m, dets[nz], obs[nz])[0]
    np.save(f"{od}/npml_{a.tag}_logit.npy", logit)
    summary[run] = dict(start=e0 + triv, best=best[0] + triv, hist=hist, secs=time.time() - t0)
    json.dump(summary, open(f"{OUT}/npml_{a.patch}_{a.tag}_summary.json", "w"), indent=1)
    print(f"{run}: val err {e0 + triv} -> {best[0] + triv}", flush=True)
