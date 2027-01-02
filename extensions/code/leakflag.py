"""leakflag.py: a size-independent network that guesses which qubits are leaked, for leakage-aware matching.

Backbone: the GenNet blocks (gennet.py): one stream per check, direction-aware messages between neighbouring checks,
GRU plus windowed attention over rounds. Head: for qubit q in round r, the mean state of the checks q touches
(a measure qubit touches its own check, a data qubit the checks it shares a CX with) in slots r and r + 1, then
an MLP gives P(q leaked in round r). Trained in simulation against the true leakage record, which is a dense
label (one per qubit and round), so it learns far faster than a network that must predict the logical flip alone.
At decode time the probabilities go to leak_matching.ReweightMatcher. All weights are shared over checks and
qubits, so a model trained on small codes runs on any distance.
usage: python leakflag.py --tag lf1 [--hours 1.5] [--train_d 3 5]
"""
import os, json, time, argparse, itertools
import multiprocessing as mp
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from gennet import CodeGraph, Block


class QubitGraph:
    """Which checks each qubit touches, from the circuit (QUBIT_COORDS of measure qubits = detector coordinates)."""
    def __init__(self, circuit, g: CodeGraph):
        qc = circuit.get_final_qubit_coordinates()
        dc = circuit.get_detector_coordinates()
        xy = sorted({tuple(np.round(dc[i][:2], 3)) for i in range(circuit.num_detectors)})
        cid = {k: i for i, k in enumerate(xy)}
        check_of = {q: cid[tuple(np.round(v[:2], 3))] for q, v in qc.items() if tuple(np.round(v[:2], 3)) in cid}
        part = {}
        for ins in circuit.flattened():
            if ins.name in ("CX", "CZ"):
                t = [x.value for x in ins.targets_copy()]
                for a, b in zip(t[0::2], t[1::2]): part.setdefault(a, set()).add(b); part.setdefault(b, set()).add(a)
        self.qubits = sorted(set(check_of) | set(itertools.chain.from_iterable(part.values())))
        rows = []
        for q in self.qubits:
            cs = [check_of[q]] if q in check_of else sorted(check_of[x] for x in part.get(q, ()) if x in check_of)
            rows.append(cs)
        self.B = np.zeros((len(self.qubits), g.nc), np.float32)          # mean over touched checks
        for i, cs in enumerate(rows): self.B[i, cs] = 1.0 / max(len(cs), 1)
        self.is_measure = np.array([q in check_of for q in self.qubits], np.float32)


class LeakFlag(nn.Module):
    def __init__(self, hidden=48, blocks=3, heads=2, window=8, causal=False, look=1, skip=False, act="relu"):
        """causal: blocks see only past rounds (streaming). look: the head reads slots r .. r + look, so a causal
        model decides on round r after `look` more rounds. causal=False, look=1 is the original lf1 model."""
        super().__init__(); self.cfg = dict(hidden=hidden, blocks=blocks, heads=heads, window=window, causal=causal, look=look, skip=skip, act=act)
        self.look, self.skip = look, skip   # skip: the head also sees the raw features of the qubit's checks (a direct path)
        self.inp = nn.Linear(5, hidden); self.stat = nn.Sequential(nn.Linear(5, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(Block(hidden, heads, window, causal) for _ in range(blocks))
        # act="gelu" with the output bias at the leak base rate: with ReLU the head can die early (all units off,
        # constant output), which happened on the Willow circuits.
        self.head = nn.Sequential(nn.Linear((look + 1) * (hidden + 5 * skip) + 1, hidden), nn.GELU() if act == "gelu" else nn.ReLU(), nn.Linear(hidden, 1))
        if act == "gelu": nn.init.constant_(self.head[2].bias, -5.0)

    def forward(self, f, g, B, ism, rounds):
        """f [N, C, T1, 5] -> leak logits [N, Q, rounds]."""
        x = self.inp(f) + self.stat(g["static"])[None, :, None, :]
        for b in self.blocks: x = b(x, g)
        q = torch.einsum("qc,ncth->nqth", B, x)                          # [N, Q, T1, h]
        if self.skip: q = torch.cat([q, torch.einsum("qc,ncth->nqth", B, f[..., :5])], -1)
        if q.shape[2] < rounds + self.look: q = F.pad(q, (0, 0, 0, rounds + self.look - q.shape[2]))
        parts = [q[:, :, j:j + rounds] for j in range(self.look + 1)]
        m = ism[None, :, None, None].expand(q.shape[0], -1, rounds, 1)
        return self.head(torch.cat(parts + [m], -1))[..., 0]


def load(path):
    ck = torch.load(path); net = LeakFlag(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.eval(); return net, ck


if __name__ == "__main__":
    from common import OUT
    from leaky_sampler import LeakySampler, memory_circuit
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--train_d", type=int, nargs="+", default=[3, 5]); ap.add_argument("--train_T", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--max_nodes", type=int, default=24 * 11); ap.add_argument("--ps", type=float, nargs="+", default=[2e-3, 3e-3, 4e-3])
    ap.add_argument("--pLs", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3, 4e-3]); ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--causal", type=int, default=0); ap.add_argument("--look", type=int, default=1); ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hours", type=float, default=1.5); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--eval_every", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="start from this checkpoint (fine-tuning)")
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    GRID = [(d, T, p, pL) for d in a.train_d for T in a.train_T for p in a.ps for pL in a.pLs if (d * d - 1) * (T + 1) <= a.max_nodes or d == 3]
    _S, _G = {}, {}

    def sampler(d, T, p):
        if (d, T, p) not in _S: _S[d, T, p] = LeakySampler(memory_circuit(d, T, p))
        return _S[d, T, p]

    def graph(d, T):
        if (d, T) not in _G:
            c = memory_circuit(d, T, 3e-3); g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g)
            _G[d, T] = (g, g.tensors(), qg, torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure))
        return _G[d, T]

    def make_batch(i):
        rng = np.random.default_rng(a.seed * 10**9 + i); d, T, p, pL = GRID[rng.integers(len(GRID))]
        D, O, L = sampler(d, T, p).sample(a.bs, pL, a.tau, seed=int(rng.integers(2**62)))
        qg = graph(d, T)[2]
        return (d, T), D, L[:, qg.qubits, :]

    VAL = [(d, 10, 3e-3, pL) for d in (3, 5, 7) for pL in (1e-3, 2e-3)] + [(d, 10, 3e-3, 0.0) for d in (3, 5)]
    val = []
    for i, (d, T, p, pL) in enumerate(VAL):
        D, O, L = sampler(d, T, p).sample(1000, pL, a.tau, seed=10**6 + 50 + i, legacy=True); val.append(((d, T), D, L[:, graph(d, T)[2].qubits, :]))

    net = LeakFlag(a.hidden, a.blocks, causal=bool(a.causal), look=a.look, skip=bool(a.skip))
    if a.init: net.load_state_dict(torch.load(a.init)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    print("params", sum(p.numel() for p in net.parameters()), flush=True)

    @torch.no_grad()
    def evaluate():
        net.eval(); out = {}
        for k, D, L in val:
            g, gt, qg, B, ism = graph(*k); lg = []
            for s in range(0, len(D), 200): lg.append(net(torch.from_numpy(g.featurize(D[s:s + 200])), gt, B, ism, L.shape[2]))
            pr = torch.sigmoid(torch.cat(lg)).numpy(); y = L.astype(bool)
            bce = float(F.binary_cross_entropy(torch.from_numpy(pr), torch.from_numpy(y.astype(np.float32))))
            prec = (y & (pr > 0.5)).sum() / max((pr > 0.5).sum(), 1); rec = (y & (pr > 0.5)).sum() / max(y.sum(), 1)
            out[f"d{k[0]}_pL{VAL[len(out)][3]:g}"] = dict(bce=bce, precision=float(prec), recall=float(rec))
        net.train(); return out

    os.makedirs(f"{OUT}/models", exist_ok=True); best, hist, t0, step = 1e9, [], time.time(), 0
    LAST = f"{OUT}/models/{a.tag}_last.pt"
    if os.path.exists(LAST):
        st = torch.load(LAST); net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"]); best, hist, step = st["best"], st["hist"], st["step"]
        t0 = time.time() - 3600 * st["hours"]; print("resumed at", step, flush=True)
    from collections import deque
    with mp.get_context("fork").Pool(1) as pool:
        q = deque(); i = step * 7
        while True:
            while len(q) < 6: q.append(pool.apply_async(make_batch, (i,))); i += 1
            k, D, L = q.popleft().get(); g, gt, qg, B, ism = graph(*k)
            frac = (time.time() - t0) / (3600 * a.hours)
            for gr in opt.param_groups: gr["lr"] = a.lr * min(1, step / 200) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1))))
            lg = net(torch.from_numpy(g.featurize(D)), gt, B, ism, L.shape[2])
            loss = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(L.astype(np.float32)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
            if step % a.eval_every == 0 or frac >= 1:
                r = evaluate(); score = float(np.mean([v["bce"] for v in r.values()]))
                hist.append(dict(step=step, hours=(time.time() - t0) / 3600, val=r))
                print(f"step {step} ({hist[-1]['hours']:.2f} h) val bce {score:.5f} | " + " ".join(f"{k2}: P{v['precision']:.2f}/R{v['recall']:.2f}" for k2, v in r.items()), flush=True)
                if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
                torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), best=best, hist=hist, step=step, hours=(time.time() - t0) / 3600), LAST)
                json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)
            if frac >= 1: break
