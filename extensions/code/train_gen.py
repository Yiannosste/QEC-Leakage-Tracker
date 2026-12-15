"""train_gen.py: train GenNet on simulated surface-code memory with leakage, one set of weights for every distance.

Training shots are drawn fresh from leaky_sampler.py in a side process (no shot is seen twice). Each batch is one
experiment (d, T, p, p_L), chosen at random from the training grid. Validation sets are fixed (seeds 10^6 + i) and
include a distance that is never trained on, so the checkpoint is chosen for how well it carries over.
The test sets (seeds 2 * 10^6 + i, eval_gen.py) are never used here.
usage: python train_gen.py --tag g1 [--train_d 3 5] [--hidden 48 --blocks 3] [--hours 3]
"""
import os, json, time, argparse, itertools
import multiprocessing as mp
import numpy as np, torch, torch.nn.functional as F
from common import OUT
from gennet import GenNet, CodeGraph, MatchFeatures
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
ap.add_argument("--train_d", type=int, nargs="+", default=[3, 5]); ap.add_argument("--train_T", type=int, nargs="+", default=[5, 10, 20])
ap.add_argument("--max_nodes", type=int, default=24 * 11, help="skip (d, T) whose checks x slots exceed this")
ap.add_argument("--ps", type=float, nargs="+", default=[2e-3, 3e-3, 4e-3]); ap.add_argument("--pLs", type=float, nargs="+", default=[0, 5e-4, 1e-3, 2e-3])
ap.add_argument("--tau", type=float, default=10.0); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--window", type=int, default=8)
ap.add_argument("--causal", type=int, default=0); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--match", type=int, default=0); ap.add_argument("--init", default=""); ap.add_argument("--val_n", type=int, default=3000)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)

VAL = [(d, T, 3e-3, pL) for d in (3, 5, 7) for T in (10,) for pL in (0, 1e-3, 2e-3)]
GRID = [(d, T, p, pL) for d in a.train_d for T in a.train_T for p in a.ps for pL in a.pLs
        if (d * d - 1) * (T + 1) <= a.max_nodes or d == 3]
_S, _M = {}, {}


def matcher(d, T, p):
    if (d, T, p) not in _M: _M[d, T, p] = MatchFeatures(memory_circuit(d, T, p).detector_error_model(decompose_errors=True))
    return _M[d, T, p]


def sampler(d, T, p):
    k = (d, T, p)
    if k not in _S: _S[k] = LeakySampler(memory_circuit(d, T, p))
    return _S[k]


def make_batch(job):
    i, (d, T, p, pL) = job
    D, O, _ = sampler(d, T, p).sample(4 * a.bs, pL, a.tau, seed=a.seed * 10**9 + i)
    keep = D.any(1)                                   # trivial shots are always "no flip"; train on the others
    D, O = D[keep][:a.bs], O[keep][:a.bs, 0]
    return (d, T, p, pL), D, O, (matcher(d, T, p)(D) if a.match else None)


START = 0


def jobs():
    rng = np.random.default_rng(a.seed + 7 + START)
    for i in itertools.count(START * 10):
        yield i, GRID[rng.integers(len(GRID))]


_G = {}


def graph(d, T):
    if (d, T) not in _G:
        g = CodeGraph(memory_circuit(d, T, 3e-3).detector_error_model()); _G[d, T] = (g, g.tensors())
    return _G[d, T]


val = []
for i, (d, T, p, pL) in enumerate(VAL):
    D, O, _ = sampler(d, T, p).sample(a.val_n, pL, a.tau, seed=10**6 + i, legacy=True)
    val.append(((d, T, p, pL), D, O[:, 0], matcher(d, T, p)(D) if a.match else None))
import pymatching
mw = {}
for k, D, O, _ in val:
    m = pymatching.Matching.from_detector_error_model(memory_circuit(k[0], k[1], k[2]).detector_error_model(decompose_errors=True))
    mw[k] = float((m.decode_batch(D)[:, 0] != O).mean())


@torch.no_grad()
def evaluate(net):
    net.eval(); res = {}
    for k, D, O, M in val:
        g, gt = graph(k[0], k[1]); wrong = 0
        for s in range(0, len(D), 512):
            mm = None if M is None else (M[0][s:s + 512], M[1][s:s + 512])
            lg = net(torch.from_numpy(g.featurize(D[s:s + 512], mm)), gt); wrong += int(((lg > 0).numpy() != O[s:s + 512]).sum())
        res[k] = wrong / len(D)
    net.train(); return res


net = GenNet(a.hidden, a.blocks, 2, a.window, bool(a.causal), bool(a.match))
if a.init: net.load_state_dict(torch.load(a.init)["state_dict"])
print("params", sum(p.numel() for p in net.parameters()), "grid", len(GRID), flush=True)
print("MWPM val", {f"d{k[0]}T{k[1]}pL{k[3]:g}": round(v, 4) for k, v in mw.items()}, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
os.makedirs(f"{OUT}/models", exist_ok=True)
best, hist, t_start, step, ls = 1e9, [], time.time(), 0, []
LAST = f"{OUT}/models/{a.tag}_last.pt"
if os.path.exists(LAST):                               # resume after a container restart
    st = torch.load(LAST); net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"])
    best, hist, step = st["best"], st["hist"], st["step"]; t_start = time.time() - 3600 * st["hours"]; START = step
    print(f"resumed at step {step} ({st['hours']:.2f} h)", flush=True)
def batches(pool, depth=6):
    from collections import deque
    it, q = jobs(), deque()
    while True:
        while len(q) < depth: q.append(pool.apply_async(make_batch, (next(it),)))
        yield q.popleft().get()


with mp.get_context("fork").Pool(1) as pool:
    for k, D, O, M in batches(pool):
        frac = (time.time() - t_start) / (3600 * a.hours)
        for gr in opt.param_groups: gr["lr"] = a.lr * min(1.0, step / 300) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1))))
        g, gt = graph(k[0], k[1])
        loss = F.binary_cross_entropy_with_logits(net(torch.from_numpy(g.featurize(D, M)), gt), torch.from_numpy(O.astype(np.float32)))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        ls.append(loss.item()); step += 1
        if step % a.eval_every == 0 or frac >= 1:
            r = evaluate(net)
            score = float(np.mean([np.log(r[k2] + 1e-4) - np.log(mw[k2] + 1e-4) for k2 in r]))   # mean log ratio to MWPM
            hist.append(dict(step=step, hours=(time.time() - t_start) / 3600, loss=float(np.mean(ls)), score=score,
                             val={f"d{k2[0]}T{k2[1]}pL{k2[3]:g}": v for k2, v in r.items()}))
            print(f"step {step} ({hist[-1]['hours']:.2f} h) loss {np.mean(ls):.4f} score {score:+.3f} | " +
                  " ".join(f"d{k2[0]}/{k2[3]:g}:{v:.4f}" for k2, v in r.items()), flush=True)
            ls = []
            if score < best:
                best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
            torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), best=best, hist=hist, step=step,
                            hours=(time.time() - t_start) / 3600), LAST)
            json.dump(dict(mwpm_val={f"d{k2[0]}T{k2[1]}pL{k2[3]:g}": v for k2, v in mw.items()}, hist=hist),
                      open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)
        if frac >= 1: break
print("done, best score", best, flush=True)
