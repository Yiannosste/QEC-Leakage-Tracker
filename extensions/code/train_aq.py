"""train_aq.py: train the AlphaQubit-style baseline (aqnet.py) exactly like our own networks.

Same data, same split (train for fitting, val for model selection, test never read here), same sampler
(a random run per step), same optimiser and schedule as train_votenet.py. One model for all 17 runs.
usage: python train_aq.py --tag aq3 --epochs 30 --steps 300 --warm 5
       python train_aq.py --tag aq1 --predict 1          # writes <EXT_OUT>/<run>/aq_<tag>_logit.npy (val + test)
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F
from common import RUNS, OUT, load_run, part_indices, T_of, alpha_of
import streamnet
from aqnet import AQNet

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--runs", nargs="*", default=RUNS)
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=256); ap.add_argument("--bs_long", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--val_n", type=int, default=3000)
ap.add_argument("--predict", type=int, default=0)
ap.add_argument("--lr_long", type=float, default=2e-4)
ap.add_argument("--warm", type=int, default=5)   # first epochs on T5, T10, T20 only (see below)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
out = f"{OUT}/models"; os.makedirs(out, exist_ok=True)


def feats(dets, run):
    f, ql = streamnet.featurize(dets, run, alpha_of(run))
    return torch.from_numpy(f), ql


if a.predict:
    ck = torch.load(f"{out}/{a.tag}.pt"); net = AQNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.eval()
    for run in a.runs:
        dets, obs, _ = load_run(run); res = np.full(len(dets), np.nan, np.float32)
        sel = np.sort(np.concatenate([part_indices(dets, "val"), part_indices(dets, "test")])); bs = max(256, 50000 // T_of(run))
        with torch.no_grad():
            for j in range(0, len(sel), bs):
                i = sel[j:j + bs]; f, ql = feats(dets[i], run); res[i] = net(f).numpy() * np.where(ql, -1, 1)
        os.makedirs(f"{OUT}/{run}", exist_ok=True); np.save(f"{OUT}/{run}/aq_{a.tag}_logit.npy", res); print(run, "done", flush=True)
    raise SystemExit

data = {}
for run in a.runs:
    dets, obs, _ = load_run(run)
    va = part_indices(dets, "val")
    if a.val_n: va = np.sort(np.random.default_rng(1).choice(va, min(a.val_n, len(va)), replace=False))
    data[run] = dict(dets=dets, obs=obs, tr=part_indices(dets, "train"), va=va)


def batch(run, idx):
    d = data[run]; f, ql = feats(d["dets"][idx], run)
    return f, torch.from_numpy((d["obs"][idx] ^ ql).astype(np.float32))


net = AQNet(a.hidden, a.layers, a.heads)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
import math
W, TOT = max(a.warm, 1) * a.steps, a.epochs * a.steps


def lr_mult(k):
    """Warm phase: 10 % linear ramp to lr, cosine down to lr_long. Then cosine from lr_long to ~0."""
    f = a.lr_long / a.lr
    if k < W:
        if k < 0.1 * W: return 0.04 + 0.96 * k / (0.1 * W)
        u = (k - 0.1 * W) / (0.9 * W); return f + (1 - f) * 0.5 * (1 + math.cos(math.pi * u))
    u = (k - W) / max(TOT - W, 1); return 0.01 * f + 0.99 * f * 0.5 * (1 + math.cos(math.pi * min(u, 1.0)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
print("params", sum(p.numel() for p in net.parameters()), flush=True)


@torch.no_grad()
def evaluate():
    net.eval(); res = {}
    for run in a.runs:
        idx = data[run]["va"]; wrong = 0; bs = max(256, 50000 // T_of(run))
        for i in range(0, len(idx), bs):
            x, y = batch(run, idx[i:i + bs]); wrong += int(((net(x) > 0).float() != y).sum())
        res[run] = wrong / len(idx)
    net.train(); return res


# Warm start: trained on all 17 runs from step one, this network sits on the "predict the per-run base rate"
# plateau and never leaves it (tested: collapse with and without the noisy alpha runs at lr 3e-4..1e-3,
# but it leaves the plateau within a few hundred steps on T5 alone and on T5, T10, T20 mixed). So the first
# `warm` epochs use T5, T10, T20 only, then all 17. The T50 and T100 batches at lr 1e-3 then give gradient spikes
# that throw it back onto the plateau within ten steps (tested); at lr 2e-4 they do not. Hence lr_long. Like AlphaQubit's pretrain then fine-tune; selection stays on val of all runs.
warm_runs = [r for r in a.runs if "alpha" not in r and T_of(r) <= 20]
best, hist, start = 1e9, [], 1
state_f = f"{out}/{a.tag}_state.pt"                    # resume after an interruption (one file, rewritten each epoch)
if os.path.exists(state_f):
    st = torch.load(state_f, weights_only=False)
    net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    rng = st["rng"]; torch.set_rng_state(st["torch_rng"]); best, hist, start = st["best"], st["hist"], st["epoch"] + 1
    print("resumed at epoch", start, flush=True)
for ep in range(start, a.epochs + 1):
    t0 = time.time(); ls = 0.0
    for _ in range(a.steps):
        pool = warm_runs if ep <= a.warm else a.runs
        run = pool[rng.integers(len(pool))]
        idx = np.sort(rng.choice(data[run]["tr"], a.bs_long if T_of(run) >= 50 else a.bs, replace=False))
        x, y = batch(run, idx)
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        ls += loss.item()
    val = evaluate(); score = float(np.mean([np.log(max(v, 1e-4)) for v in val.values()]))
    hist.append(dict(epoch=ep, loss=ls / a.steps, val=val, score=score, sec=time.time() - t0))
    print(f"ep {ep} loss {ls / a.steps:.4f} gmean_val {np.exp(score):.4f} ({time.time() - t0:.0f}s)", flush=True)
    if score < best:
        best = score
        torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), epoch=ep), f"{out}/{a.tag}.pt")
    json.dump(hist, open(f"{out}/{a.tag}_hist.json", "w"))
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng, torch_rng=torch.get_rng_state(),
                    best=best, hist=hist, epoch=ep), state_f + ".tmp")
    os.replace(state_f + ".tmp", state_f)
