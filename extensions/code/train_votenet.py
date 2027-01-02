"""train_votenet.py: train VoteNet on the TRAIN split of the ibm_berlin stability runs, select on VAL.

The test split is never read here. One model for all 17 (T, alpha) settings by default (as Lange et al.), with
the known rotation angle alpha given as an input (--cond); --runs restricts the settings.
usage: python train_votenet.py --tag v1 --epochs 40
"""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn.functional as F
from common import RUNS, OUT, load_run, part_indices, T_of, alpha_of
from votenet import VoteNet, featurize, n_channels
import streamnet

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--runs", nargs="*", default=RUNS)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--hidden", type=int, default=96); ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--variant", default="full"); ap.add_argument("--cond", type=int, default=1)
ap.add_argument("--pool", default="sum"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--wd", type=float, default=0.0)
ap.add_argument("--dropout", type=float, default=0.0); ap.add_argument("--init", default=None)
ap.add_argument("--train_frac", type=float, default=1.0)
ap.add_argument("--model", default="vote", choices=["vote", "stream"]); ap.add_argument("--blocks", type=int, default=2)
ap.add_argument("--readout", default="both"); ap.add_argument("--val_n", type=int, default=0)
ap.add_argument("--parity", type=int, default=0)
ap.add_argument("--att", type=int, default=1)
ap.add_argument("--bs_long", type=int, default=0)   # batch size for runs with T >= 50 (0: same as --bs)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
out = f"{OUT}/models"; os.makedirs(out, exist_ok=True)

data = {}
for run in a.runs:
    dets, obs, _ = load_run(run)
    tr = part_indices(dets, "train"); va = part_indices(dets, "val")
    if a.train_frac < 1: tr = tr[:int(len(tr) * a.train_frac)]
    if a.val_n: va = np.sort(np.random.default_rng(1).choice(va, min(a.val_n, len(va)), replace=False))   # cheaper per-epoch check
    data[run] = dict(dets=dets, obs=obs, tr=tr, va=va)


def batch(run, idx):
    d = data[run]
    if a.model == "stream":
        f, ql = streamnet.featurize(d["dets"][idx], run, alpha_of(run) if a.cond else 0.0)
        return torch.from_numpy(f), torch.from_numpy((d["obs"][idx] ^ ql).astype(np.float32)), None
    f, ql = featurize(d["dets"][idx], run, a.variant)
    y = (d["obs"][idx] ^ ql).astype(np.float32)
    cond = torch.full((len(idx), 1), alpha_of(run)) if a.cond else None
    return torch.from_numpy(f), torch.from_numpy(y), cond


if a.model == "stream":
    _net = streamnet.StreamNet(a.hidden, a.blocks, readout=a.readout, att=bool(a.att))
    class _Wrap(torch.nn.Module):                      # same call signature as VoteNet
        def __init__(self): super().__init__(); self.m = _net; self.cfg = _net.cfg
        def forward(self, x, cond=None): return self.m(x)
        def state_dict(self, *k, **kw): return self.m.state_dict(*k, **kw)
        def load_state_dict(self, sd, *k, **kw): return self.m.load_state_dict(sd, *k, **kw)
    net = _Wrap()
else:
    net = VoteNet(n_channels(a.variant), a.hidden, a.layers, n_cond=a.cond, dropout=a.dropout, pool=a.pool, parity=bool(a.parity))
if a.init: net.load_state_dict(torch.load(a.init)["state_dict"])
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps, pct_start=0.1)
print("params", sum(p.numel() for p in net.parameters()), flush=True)


@torch.no_grad()
def evaluate(part="va"):
    net.eval(); res = {}
    for run in a.runs:
        idx = data[run][part]; wrong = 0; bs = max(512, 100000 // T_of(run))
        for i in range(0, len(idx), bs):
            x, y, c = batch(run, idx[i:i + bs]); wrong += int(((net(x, c) > 0).float() != y).sum())
        res[run] = wrong / len(idx)
    net.train(); return res


best, hist = 1e9, []
for ep in range(1, a.epochs + 1):
    t0 = time.time(); ls = 0.0
    for _ in range(a.steps):
        run = a.runs[rng.integers(len(a.runs))]
        idx = np.sort(rng.choice(data[run]["tr"], a.bs_long if (a.bs_long and T_of(run) >= 50) else a.bs, replace=False))
        x, y, c = batch(run, idx)
        loss = F.binary_cross_entropy_with_logits(net(x, c), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        ls += loss.item()
    val = evaluate(); score = float(np.mean([np.log(max(v, 1e-4)) for v in val.values()]))  # geometric mean of val P_fail
    hist.append(dict(epoch=ep, loss=ls / a.steps, val=val, score=score, sec=time.time() - t0))
    print(f"ep {ep} loss {ls / a.steps:.4f} gmean_val {np.exp(score):.4f} " +
          " ".join(f"{k.replace('alpha', 'a')}:{v:.4f}" for k, v in val.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    if score < best:
        best = score
        torch.save(dict(cfg=net.cfg, variant=a.variant, model=a.model, cond=a.cond, state_dict=net.state_dict(), args=vars(a), epoch=ep), f"{out}/{a.tag}.pt")
    json.dump(hist, open(f"{out}/{a.tag}_hist.json", "w"))
