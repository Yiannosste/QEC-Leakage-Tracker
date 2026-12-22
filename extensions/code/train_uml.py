"""train_uml.py: one exact-ML decoder per ibm_berlin patch for every number of rounds.

Model (learned_ml.LearnedML + prior_net.PriorNet):
  * Mechanism logits are shared across rounds and runs: every mechanism gets a class key (its checks, their round
    offsets, whether they sit in the first or last round, the observable). theta_class is learned from the labels.
  * A per-run scalar bias (one number per experiment: they were taken at different times).
  * PriorNet reads the whole syndrome (all checks, plus the position of each round in the shot) and shifts the
    logits of the mechanisms per shot. Its output starts at zero.
  * The decision is exact maximum likelihood under that per-shot model. --zonly: memory runs are decoded on the
    Z checks only (marginal model); the network still sees the X checks, so it can bring their information in.
Training: batches of one run at a time, runs drawn with probability ~ 1/sqrt(T). Selection: pooled val failures.
Output: <OUT>/uml/<patch>_<tag>.pt, <OUT>/<patch>/<run>/uml_<tag>_logit.npy (val; test with --test).
"""
import os, sys, json, time, argparse
from collections import defaultdict
import numpy as np, torch, stim
import torch.nn.functional as F
from common import paths, OUT, load_run, part_indices, patch_layout, T_of
from offline_baselines import refit_dem, decompose_like
from ml_sweep import dem_errors
from learned_ml import LearnedML, mech_det_matrix, project_errs
from prior_net import PriorNet

ap = argparse.ArgumentParser()
ap.add_argument("--patch", default="memory_d3_q85")
ap.add_argument("--runs", nargs="*", default=["T5", "T10", "T20", "T30", "T50"])
ap.add_argument("--train_runs", nargs="*", default=None, help="runs used for training (default: all)")
ap.add_argument("--tag", default="u1")
ap.add_argument("--zonly", action="store_true")
ap.add_argument("--hours", type=float, default=2.0)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lr_dem", type=float, default=1e-2)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--no_net", action="store_true")
ap.add_argument("--eval_every", type=int, default=300)
ap.add_argument("--val_max", type=int, default=3000, help="val shots per run during training (0: all)")
ap.add_argument("--init", default="", help="resume from <OUT>/uml/<patch>_<init>.pt")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--final", action="store_true", help="no training: score full val (and test with --test)")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(f"{OUT}/uml", exist_ok=True)
sys.path.insert(0, paths.GNNRNN_REPO)


def run_dir(run):
    return f"{OUT}/{run}" if a.patch == "stability_d3" else f"{OUT}/{a.patch}/{run}"


class Run:
    def __init__(self, run):
        self.name, self.T = run, T_of(run)
        dets, obs, dem = load_run(run, a.patch)
        os.makedirs(run_dir(run), exist_ok=True)
        path = f"{run_dir(run)}/dem_train.dem"
        if not os.path.exists(path):
            dtr = refit_dem(dem, dets[part_indices(dets, "train")])
            (decompose_like(dtr, run) if a.patch == "stability_d3" else dtr).to_file(path)
        errs = dem_errors(stim.DetectorErrorModel.from_file(path))
        lay = patch_layout(a.patch, run)
        self.full_lay, self.nc, self.R = lay, int(lay[:, 0].max()) + 1, self.T + 1
        kept = np.arange(len(lay))
        if a.zonly:
            from gnnrnn.data import IBM_PATCHES
            keep = np.array([s not in IBM_PATCHES[a.patch][1] for s in lay[:, 0]])
            errs, kept = project_errs(errs, keep)
        self.kept = torch.tensor(kept)
        self.ml = LearnedML(errs, lay[kept, 1], K=1)
        ml_lay = lay[kept]
        self.keys = []
        for ds, o, p in errs:
            r0 = min((ml_lay[x, 1] for x in ds), default=0)
            self.keys.append((int(o), tuple(sorted((int(ml_lay[x, 0]), int(ml_lay[x, 1] - r0),
                                                    bool(ml_lay[x, 1] == 0), bool(ml_lay[x, 1] == self.T)) for x in ds))))
        self.p0 = np.array([e[2] for e in errs])
        # mechanism -> mean of the network output over its detectors (full detector ids)
        A = mech_det_matrix(errs, len(kept)).to_dense()
        self.A = torch.zeros(len(errs), len(lay), dtype=torch.float64); self.A[:, self.kept] = A
        self.dets, self.obs = dets, obs
        self.tr = part_indices(dets, "train"); self.tr = self.tr[dets[self.tr].any(1)]
        flat = lay[:, 0] * self.R + lay[:, 1]
        self.flat = torch.tensor(flat)
        m = torch.zeros(self.nc * self.R); m[self.flat] = 1
        pos = torch.zeros(2, self.R)
        pos[0] = torch.arange(self.R) / self.T; pos[1] = torch.arange(self.R) / 50.0
        self.mask, self.pos = m.view(1, self.nc, self.R), pos.view(1, 2, self.R)

    def grid(self, idx):
        x = torch.from_numpy(self.dets[idx])
        g = torch.zeros(len(idx), self.nc * self.R); g[:, self.flat] = x.float()
        B = len(idx)
        return torch.cat([g.view(B, self.nc, self.R), self.mask.expand(B, -1, -1), self.pos.expand(B, -1, -1)], 1), x


runs = [Run(r) for r in a.runs]
train_runs = [r for r in runs if a.train_runs is None or r.name in a.train_runs]
# shared class table
cls = {}
for r in runs:
    r.cid = torch.tensor([cls.setdefault(k, len(cls)) for k in r.keys])
init = np.zeros(len(cls)); cnt = np.zeros(len(cls))
for r in runs:
    z = np.log(2 * r.p0.clip(1e-6, 0.45) / (1 - 2 * r.p0.clip(1e-6, 0.45)))
    np.add.at(init, r.cid.numpy(), z); np.add.at(cnt, r.cid.numpy(), 1)
print(f"{a.patch}: {len(cls)} mechanism classes for {sum(len(r.keys) for r in runs)} mechanisms; widths",
      [r.ml.width for r in runs], flush=True)


class UML(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(init / np.maximum(cnt, 1)))
        self.bias = torch.nn.Parameter(torch.zeros(len(runs), dtype=torch.float64))
        nc = runs[0].nc
        self.net = PriorNet(nc, hidden=a.hidden, extra=2)

    def forward(self, ri, idx):
        r = runs[ri]
        g, x = r.grid(idx)
        th = self.theta[r.cid] + self.bias[ri]
        off = None
        if not a.no_net:
            u = self.net(g[:, :r.nc], g[:, r.nc:]).reshape(len(idx), -1)[:, r.flat].double()
            off = u @ r.A.T
        return r.ml(x[:, r.kept], off=off, theta=th)


m = UML()
if a.init:
    m.load_state_dict(torch.load(f"{OUT}/uml/{a.patch}_{a.init}.pt")); print("resumed", a.init)


def evaluate(ri, part, cap=0):
    r = runs[ri]
    idx = part_indices(r.dets, part)
    nz, tv = idx[r.dets[idx].any(1)], idx[~r.dets[idx].any(1)]
    if cap:
        nz = nz[:cap]
    out = []
    with torch.no_grad():
        for i in range(0, len(nz), 512):
            out.append(m(ri, nz[i:i + 512]))
    lg = torch.cat(out).numpy() if out else np.zeros(0)
    err = int(((lg > 0) != r.obs[nz]).sum()) + (0 if cap else int(r.obs[tv].sum()))
    return err, nz, lg


def val_all(cap):
    res = {r.name: evaluate(i, "val", cap)[0] for i, r in enumerate(runs)}
    return sum(res.values()), res


if not a.final:
    opt = torch.optim.AdamW([dict(params=m.net.parameters(), lr=a.lr, weight_decay=1e-4),
                             dict(params=[m.theta, m.bias], lr=a.lr_dem, weight_decay=0.0)])
    w = np.array([1 / np.sqrt(r.T) for r in train_runs]); w /= w.sum()
    tri = [runs.index(r) for r in train_runs]
    rng = np.random.default_rng(1 + a.seed)
    t0, step = time.time(), 0
    best, hist = None, []
    tot, res = val_all(a.val_max)
    best = tot; torch.save(m.state_dict(), f"{OUT}/uml/{a.patch}_{a.tag}.pt")
    print(f"step 0: val {tot} {res}", flush=True)
    while time.time() - t0 < a.hours * 3600:
        k = rng.choice(len(tri), p=w); ri = tri[k]; r = runs[ri]
        b = rng.choice(r.tr, a.bs, replace=False)
        frac = min(1.0, (time.time() - t0) / (a.hours * 3600))
        for gi, base in enumerate([a.lr, a.lr_dem]):          # short warm-up, cosine decay over the time budget
            opt.param_groups[gi]["lr"] = base * min(1.0, step / 100) * 0.5 * (1 + np.cos(np.pi * frac))
        loss = F.binary_cross_entropy_with_logits(m(ri, b), torch.from_numpy(r.obs[b]).double())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1
        if step % a.eval_every == 0:
            tot, res = val_all(a.val_max)
            hist.append(dict(step=step, secs=time.time() - t0, val=tot, per_run=res))
            print(f"step {step} ({time.time() - t0:.0f} s): val {tot} {res}", flush=True)
            if tot < best:
                best = tot; torch.save(m.state_dict(), f"{OUT}/uml/{a.patch}_{a.tag}.pt")
            json.dump(hist, open(f"{OUT}/uml/{a.patch}_{a.tag}_hist.json", "w"), indent=1)
    m.load_state_dict(torch.load(f"{OUT}/uml/{a.patch}_{a.tag}.pt"))

# full scoring
out = {}
for i, r in enumerate(runs):
    logit = np.zeros(len(r.dets))
    for part in (["val", "test"] if a.test else ["val"]):
        err, nz, lg = evaluate(i, part)
        idx = part_indices(r.dets, part)
        logit[idx] = -8.0; logit[nz] = lg
        out[f"{r.name}_{part}"] = dict(errors=err, shots=len(idx))
    np.save(f"{run_dir(r.name)}/uml_{a.tag}_logit.npy", logit)
    print(r.name, {k: v for k, v in out.items() if k.startswith(r.name + "_")}, flush=True)
json.dump(out, open(f"{OUT}/uml/{a.patch}_{a.tag}_scores.json", "w"), indent=1)
print("total val", sum(v["errors"] for k, v in out.items() if k.endswith("_val")))
