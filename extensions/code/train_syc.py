"""train_syc.py: the decoder of train_uml.py on Google's Sycamore data. One model per (basis, d, center) and fold,
all rounds together. Same recipe as on ibm_berlin: mechanism classes shared across rounds, exact ML, labels only.

d = 3: exact ML on all checks. d = 5: on the checks of the measured basis (--zonly rule of the ibm runs).
--no_net: fixed noise model. Without it PriorNet shifts the model per shot.
The training half gives 5120 shots per run for val. The other half is only read with --test, once, after training.
Output: <SYC_OUT>/<name>.pt, .json (val, history), with --test <name>_test.json and <name>_test_wrong.npz
"""
import os, json, time, argparse
import numpy as np, torch
import torch.nn.functional as F
import syc_io
from ml_sweep import dem_errors
from learned_ml import LearnedML, mech_det_matrix, project_errs
from prior_net import PriorNet

ap = argparse.ArgumentParser()
ap.add_argument("--basis", required=True); ap.add_argument("--d", type=int, required=True)
ap.add_argument("--center", required=True); ap.add_argument("--fold", choices=["even", "odd"], required=True)
ap.add_argument("--no_net", action="store_true"); ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lr_dem", type=float, default=1e-2); ap.add_argument("--eval_every", type=int, default=150)
ap.add_argument("--val_max", type=int, default=1500); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--rounds", type=int, nargs="*", default=None)
ap.add_argument("--device", default="cpu"); ap.add_argument("--eval_bs", type=int, default=512)
ap.add_argument("--max_steps", type=int, default=None, help="stop after this many steps of this call (timing and checks only)")
ap.add_argument("--test", action="store_true", help="no training: load the checkpoint and score the test half")
a = ap.parse_args()
DEV = torch.device(a.device); NOT_RECIPE = ("threads", "device", "eval_bs", "max_steps")   # do not change the result
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(1 + a.seed)
OUT = os.environ.get("SYC_OUT", "syc_out"); os.makedirs(OUT, exist_ok=True)
NAME = f"{OUT}/b{a.basis}_d{a.d}_{a.center}_{a.fold}_{'static' if a.no_net else 'net'}_s{a.seed}"
folders = syc_io.experiments()[(a.basis, a.d, a.center)]
RS = a.rounds or sorted(folders)


class Run:
    def __init__(self, T):
        self.T, self.R = T, T + 1
        self.dets, self.obs, lay, basis = syc_io.load(folders, a.d, T)
        self.tr, self.va, self.te = syc_io.split(len(self.obs), a.fold)
        self.tr = self.tr[self.dets[self.tr].any(1)]
        errs = dem_errors(syc_io.dem(folders[T], a.fold)); kept = np.arange(len(lay)); self.nc = len(basis)
        if a.d == 5: errs, kept = project_errs(errs, basis[lay[:, 0]])
        self.kept = torch.tensor(kept); ml = lay[kept]
        self.ml = LearnedML(errs, ml[:, 1], K=1).to(DEV)
        self.ml.plan = [(n, None if P is None else P.to(DEV), None if i is None else i.to(DEV), c, w) for n, P, i, c, w in self.ml.plan]
        self.ml.free, self.ml.free_obs = self.ml.free.to(DEV), self.ml.free_obs.to(DEV)
        self.keys, self.p0 = [], np.array([e[2] for e in errs]).clip(1e-6, 0.45)
        for ds, o, _ in errs:
            r0 = min((ml[x, 1] for x in ds), default=0)
            self.keys.append((int(o), tuple(sorted((int(ml[x, 0]), int(ml[x, 1] - r0), bool(ml[x, 1] == 0), bool(ml[x, 1] == T)) for x in ds))))
        self.A = torch.zeros(len(errs), len(lay), dtype=torch.float64)
        self.A[:, self.kept] = mech_det_matrix(errs, len(kept)).to_dense()
        self.flat = torch.tensor(lay[:, 0] * self.R + lay[:, 1])
        m = torch.zeros(self.nc * self.R); m[self.flat] = 1
        self.extra = torch.cat([m.view(1, self.nc, self.R), torch.stack([torch.arange(self.R) / T, torch.arange(self.R) / 50.0])[None]], 1).float()


runs = [Run(T) for T in RS]
cls = {}
for r in runs: r.cid = torch.tensor([cls.setdefault(k, len(cls)) for k in r.keys], device=DEV)
init, cnt = np.zeros(len(cls)), np.zeros(len(cls))
for r in runs:
    np.add.at(init, r.cid.cpu().numpy(), np.log(2 * r.p0 / (1 - 2 * r.p0))); np.add.at(cnt, r.cid.cpu().numpy(), 1)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(init / cnt))
        self.bias = torch.nn.Parameter(torch.zeros(len(runs), dtype=torch.float64))
        self.net = None if a.no_net else PriorNet(runs[0].nc, extra=2)

    def forward(self, ri, idx):
        r = runs[ri]; x = torch.from_numpy(r.dets[idx]); off = None
        if self.net is not None:
            g = torch.zeros(len(idx), r.nc * r.R); g[:, r.flat] = x.float()
            u = self.net(g.view(len(idx), r.nc, r.R), r.extra.expand(len(idx), -1, -1))
            off = u.reshape(len(idx), -1)[:, r.flat].double() @ r.A.T
        return r.ml(x[:, r.kept].to(DEV), off=off, theta=self.theta[r.cid] + self.bias[ri])


assert a.no_net or DEV.type == "cpu", "PriorNet has no device handling yet"
m = Model().to(DEV)
print(NAME, f"{len(cls)} classes, {sum(p.numel() for p in m.parameters())} trained numbers, widths", [r.ml.width for r in runs], flush=True)


def wrong(ri, idx):
    """An empty syndrome is always read as 'no flip'."""
    r = runs[ri]; nz = r.dets[idx].any(1); p = np.zeros(len(idx), bool); q = idx[nz]
    with torch.no_grad():
        if len(q): p[nz] = torch.cat([m(ri, q[i:i + a.eval_bs]) for i in range(0, len(q), a.eval_bs)]).cpu().numpy() > 0
    return p != r.obs[idx]


if a.test:
    assert not os.path.exists(NAME + "_test.json"), "test was already scored"
    m.load_state_dict(torch.load(NAME + ".pt", map_location=DEV))
    w = {f"r{r.T}": wrong(i, r.te) for i, r in enumerate(runs)}
    np.savez_compressed(NAME + "_test_wrong.npz", **w)
    json.dump({k: dict(errors=int(v.sum()), shots=len(v)) for k, v in w.items()}, open(NAME + "_test.json", "w"), indent=1)
    print({k: int(v.sum()) for k, v in w.items()}); raise SystemExit

groups = [dict(params=[m.theta, m.bias], lr=a.lr_dem, weight_decay=0.0)]
if m.net is not None: groups.append(dict(params=m.net.parameters(), lr=a.lr, weight_decay=1e-4))
opt = torch.optim.AdamW(groups); base = [g["lr"] for g in groups]
w = np.array([1 / np.sqrt(r.T) for r in runs]); w /= w.sum()
val = lambda cap: {f"r{r.T}": int(wrong(i, r.va[:cap] if cap else r.va).sum()) for i, r in enumerate(runs)}
t0, start, RES = time.time(), 0, NAME + "_resume.pt"
if os.path.exists(RES):                                      # interrupted run: go on exactly where it was
    s = torch.load(RES, weights_only=False, map_location=DEV); assert {k: x for k, x in s["args"].items() if k not in NOT_RECIPE} == {k: x for k, x in vars(a).items() if k not in NOT_RECIPE}, "other arguments"
    m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); rng.bit_generator.state = s["rng"]
    best, hist, start = s["best"], s["hist"], s["step"]; torch.save(s["best_model"], NAME + ".pt")
    print("resumed at step", start, "best val", best, flush=True)
else:
    best = sum(val(a.val_max).values()); hist = [dict(step=0, val=best)]
    torch.save(m.state_dict(), NAME + ".pt"); print("step 0 val", best, flush=True)
for step in range(start + 1, a.steps + 1):
    ri = rng.choice(len(runs), p=w); r = runs[ri]; b = rng.choice(r.tr, min(a.bs, len(r.tr)), replace=False)
    for g, l in zip(opt.param_groups, base): g["lr"] = l * min(1.0, step / 100) * 0.5 * (1 + np.cos(np.pi * step / a.steps))
    loss = F.binary_cross_entropy_with_logits(m(ri, b), torch.from_numpy(r.obs[b]).double().to(DEV))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if a.max_steps: print("loss", step, r.T, repr(loss.item()), f"{time.time() - t0:.2f}", flush=True)
    if a.max_steps and step == start + a.max_steps: raise SystemExit
    if step % a.eval_every == 0:
        s = sum(val(a.val_max).values()); hist.append(dict(step=step, val=s, secs=round(time.time() - t0)))
        print(f"step {step} ({time.time() - t0:.0f} s) val {s}", flush=True)
        if s < best: best = s; torch.save(m.state_dict(), NAME + ".pt")
        torch.save(dict(args={k: x for k, x in vars(a).items() if k not in NOT_RECIPE}, model=m.state_dict(), opt=opt.state_dict(),
                        rng=rng.bit_generator.state, best=best, hist=hist, step=step, best_model=torch.load(NAME + ".pt", map_location=DEV)), RES + ".tmp")
        os.replace(RES + ".tmp", RES)
m.load_state_dict(torch.load(NAME + ".pt", map_location=DEV)); full = val(0)
goog = {}
for r in runs:                                               # Google's decoders on the same val shots
    for k, p in syc_io.google_predictions(folders[r.T]).items(): goog[k] = goog.get(k, 0) + int((p[r.va] != r.obs[r.va]).sum())
json.dump(dict(args=vars(a), classes=len(cls), hist=hist, val=full, val_total=sum(full.values()), google_val=goog), open(NAME + ".json", "w"), indent=1)
if os.path.exists(RES): os.remove(RES)
print("full val", sum(full.values()), "google on the same shots", goog, flush=True)
