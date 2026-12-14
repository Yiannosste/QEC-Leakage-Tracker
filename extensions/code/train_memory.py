"""train_memory.py: the same recurrent decoder on the ibm_berlin MEMORY runs (exploratory, see notes/03).

A memory experiment is not a vote, so there is no reading q_r. The network gets, per round, the detection events
of every check and each check's running value (cumulative parity of its detection events), and predicts the
logical flip directly. Same splits as Lange et al. (train / val / test, seed 42). Selection on val.
usage: python train_memory.py --patch memory_d3_q36 --tag mem_q36 [--final 1 to also score the test split once]
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F, stim
from common import OUT, paths, split_indices, wilson
from votenet import VoteNet
from gnnrnn.data import IBM_PATCHES

ap = argparse.ArgumentParser(); ap.add_argument("--patch", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--rounds", type=int, nargs="*", default=[5, 10, 20, 30, 50]); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--bs", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--hidden", type=int, default=96); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--final", type=int, default=0); ap.add_argument("--wd", type=float, default=0.0)
ap.add_argument("--dropout", type=float, default=0.0)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
anc, xt = IBM_PATCHES[a.patch]; nc = len(anc); z = [i for i in range(nc) if i not in xt]; root = f"{paths.IBM_BERLIN}/{a.patch}"


def layout(T):
    return np.array([(i, 0) for i in z] + [(i, r) for r in range(1, T) for i in range(nc)] + [(i, T) for i in z])


def featurize(dets, T):
    L = layout(T); N = len(dets)
    D = np.zeros((N, nc, T + 1), np.float32); D[:, L[:, 0], L[:, 1]] = dets
    V = np.zeros((nc, T + 1), np.float32); V[L[:, 0], L[:, 1]] = 1
    C = 1 - 2 * (np.cumsum(D, axis=2) % 2); pos = np.arange(T + 1, dtype=np.float32)
    return np.concatenate([D.transpose(0, 2, 1), np.broadcast_to(V.T, (N, T + 1, nc)), C.transpose(0, 2, 1),
                           np.broadcast_to((pos / 100)[None, :, None], (N, T + 1, 1)),
                           np.broadcast_to(((T - pos) / 100)[None, :, None], (N, T + 1, 1))], axis=2).astype(np.float32)


data = {}
for T in a.rounds:
    nd = 2 * len(z) + (T - 1) * nc
    dets = stim.read_shot_data_file(path=f"{root}/T{T}/detection_events.b8", format="b8", num_measurements=nd).astype(bool)
    obs = stim.read_shot_data_file(path=f"{root}/T{T}/logical_flips.b8", format="b8", num_measurements=1)[:, 0].astype(np.float32)
    nt, tv = np.nonzero(dets.any(1))[0], np.nonzero(~dets.any(1))[0]
    part = {p: np.sort(np.concatenate([nt[split_indices(len(nt), p)], tv[split_indices(len(tv), p)]])) for p in ("train", "val", "test")}
    data[T] = dict(dets=dets, obs=obs, **part)

net = VoteNet(3 * nc + 2, a.hidden, a.layers, dropout=a.dropout)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps, pct_start=0.1)
print("params", sum(p.numel() for p in net.parameters()), flush=True)


@torch.no_grad()
def evaluate(part):
    net.eval(); res = {}
    for T in a.rounds:
        idx = data[T][part]; wrong = 0
        for i in range(0, len(idx), 2048):
            ix = idx[i:i + 2048]; lg = net(torch.from_numpy(featurize(data[T]["dets"][ix], T)))
            wrong += int(((lg > 0).float().numpy() != data[T]["obs"][ix]).sum())
        res[T] = (wrong, len(idx))
    net.train(); return res


os.makedirs(f"{OUT}/models", exist_ok=True); best = 1e9; hist = []
for ep in range(1, a.epochs + 1):
    t0 = time.time(); ls = 0
    for _ in range(a.steps):
        T = a.rounds[rng.integers(len(a.rounds))]; ix = np.sort(rng.choice(data[T]["train"], a.bs, replace=False))
        loss = F.binary_cross_entropy_with_logits(net(torch.from_numpy(featurize(data[T]["dets"][ix], T))), torch.from_numpy(data[T]["obs"][ix]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); ls += loss.item()
    val = evaluate("val"); score = float(np.mean([w / n for w, n in val.values()]))
    hist.append(dict(epoch=ep, loss=ls / a.steps, val={T: w / n for T, (w, n) in val.items()}))
    print(f"ep {ep} loss {ls / a.steps:.4f} val " + " ".join(f"T{T}:{w / n:.4f}" for T, (w, n) in val.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), epoch=ep), f"{OUT}/models/{a.tag}.pt")
    json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"))
if a.final:
    net.load_state_dict(torch.load(f"{OUT}/models/{a.tag}.pt")["state_dict"]); test = evaluate("test")
    ship = {r["rounds"]: r for r in json.load(open(f"{paths.GNNRNN_REPO}/results/ibm_{a.patch}.json"))}
    res = {T: dict(fails=w, shots=n, pfail=w / n, ci=wilson(w, n)) for T, (w, n) in test.items()}
    json.dump(res, open(f"{OUT}/models/{a.tag}_test.json", "w"), indent=1)
    for T, r in res.items(): print(f"TEST T{T}: {r['pfail']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] on {r['shots']}", flush=True)
