"""hmmvote.py: a burst-channel vote. A hidden Markov model with K modes on the sequence of readings.

The readings q_r = s_r xor s_0 are known from the detection events. Under hypothesis g (g = s_0) the reading
errors are e_r = q_r xor g. The model is a Markov chain on (mode m_r, error e_r) with a transition matrix that
drifts linearly with the round index, plus a per-mode emission for a coarse summary of the round's detection
events (how many X checks and Z checks fired). The decoder output is the log-likelihood ratio
    logit = log P(events | g = 1) - log P(events | g = 0),
computed with the forward algorithm. All parameters (about 2*(2K)^2 + 21K numbers) are trained on the labelled
train split by gradient descent on the cross-entropy of that logit ("discriminative HMM").

K = 1 without emissions is a drift-aware Markov vote; K >= 2 is a Gilbert-Elliott style burst channel.
usage: python hmmvote.py --K 4 [--runs T100 ...]   (one model per run; selection on val; test saved, not printed)
"""
import os, sys, json, argparse
import numpy as np, torch, torch.nn.functional as F
from common import RUNS, OUT, load_run, part_indices, T_of, X_TYPE, detector_layout

XI = sorted(X_TYPE); ZI = [i for i in range(8) if i not in X_TYPE]


def readings(dets, run):
    """q [N, T] (0/1), cat [N, T] in 0..20 = 3 * (#X checks fired) + (#Z checks fired), for rounds 0..T-1."""
    T = T_of(run); L = detector_layout(run); N = len(dets)
    D = np.zeros((N, 8, T + 1), np.int64); D[:, L[:, 0], L[:, 1]] = dets
    nx = D[:, XI, :T].sum(1); nz = D[:, ZI, :T].sum(1)
    q = np.cumsum(nx % 2, axis=1) % 2
    return q, 3 * nx + nz


class HMMVote(torch.nn.Module):
    def __init__(self, K=4, emit=True, drift=True):
        super().__init__()
        S = 2 * K; self.K, self.emit, self.drift = K, emit, drift
        A0 = torch.zeros(S, S)
        for s in range(S):                       # start near "stay in the same mode, error rate 0.2"
            for t in range(S):
                A0[s, t] = (2.0 if s // 2 == t // 2 else -2.0) + (1.0 if t % 2 == 0 else -0.5) + 0.3 * torch.randn(())
        self.A0 = torch.nn.Parameter(A0); self.A1 = torch.nn.Parameter(torch.zeros(S, S))
        self.pi = torch.nn.Parameter(torch.zeros(S)); self.B = torch.nn.Parameter(0.01 * torch.randn(K, 21))

    def loglik(self, e, cat):
        """e [N, T] long (error path under one hypothesis), cat [N, T] long -> log-likelihood [N]."""
        N, T = e.shape; K = self.K
        logB = F.log_softmax(self.B, dim=1) if self.emit else torch.zeros(K, 21)
        idx = lambda r: (2 * torch.arange(K)[None, :] + e[:, r, None])            # [N, K] state index of every mode
        a = torch.log_softmax(self.pi, 0)[idx(0)] + logB[:, cat[:, 0]].T          # [N, K]
        for r in range(1, T):
            A = F.log_softmax(self.A0 + (self.A1 * (r / 100.0) if self.drift else 0), dim=1)   # [S, S]
            M = A[idx(r - 1)[:, :, None], idx(r)[:, None, :]]                     # [N, K, K]
            a = torch.logsumexp(a[:, :, None] + M, dim=1) + logB[:, cat[:, r]].T
        return torch.logsumexp(a, dim=1)

    def forward(self, q, cat):
        return self.loglik(1 - q, cat) - self.loglik(q, cat)


def check_readings(dets, run):
    """Per X check: x [N, 6, T] running value of the check relative to round 0, cat [N, 6, T] in 0..17 =
    3 * (# other X checks fired this round) + (# Z checks fired this round)."""
    T = T_of(run); L = detector_layout(run); N = len(dets)
    D = np.zeros((N, 8, T + 1), np.int64); D[:, L[:, 0], L[:, 1]] = dets
    X = D[:, XI, :T]; nz = D[:, ZI, :T].sum(1)
    return np.cumsum(X, axis=2) % 2, 3 * (X.sum(1, keepdims=True) - X) + nz[:, None, :]


class FactorialHMMVote(torch.nn.Module):
    """Estimator A (HMM on the product reading) plus estimator B (one HMM per X check, combined with the parity
    rule tanh(L/2) = prod tanh(L_c/2)). The logit is L_A + L_B. mode: 'A', 'B' or 'AB'."""
    def __init__(self, K=4, KB=4, mode="AB"):
        super().__init__()
        self.mode = mode; self.A = HMMVote(K); self.B = torch.nn.ModuleList(HMMVote(KB) for _ in range(6))

    def forward(self, q, cat, x, xcat):
        out = 0
        if "A" in self.mode: out = out + self.A(q, cat)
        if "B" in self.mode:
            Lc = torch.stack([self.B[c](x[:, c], xcat[:, c]) for c in range(6)], 1)
            out = out - 2 * torch.atanh(torch.prod(-torch.tanh(Lc / 2), dim=1).clamp(-1 + 1e-6, 1 - 1e-6))
        return out


def fit(run, K, emit, drift, epochs, seed, log=print, factorial=None, KB=4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dets, obs, _ = load_run(run); q, cat = readings(dets, run)
    y = (obs ^ q[:, -1].astype(bool)).astype(np.float32)
    tr, va, te = (part_indices(dets, p) for p in ("train", "val", "test"))
    tq, tc, ty = torch.from_numpy(q), torch.from_numpy(cat), torch.from_numpy(y)
    if factorial:
        x, xc = check_readings(dets, run); tx, txc = torch.from_numpy(x), torch.from_numpy(xc)
        core = FactorialHMMVote(K, KB, factorial)
        class _W(torch.nn.Module):                     # bind the extra inputs by shot index
            def __init__(s): super().__init__(); s.core = core; s.ix = None
            def forward(s, q_, c_): return s.core(q_, c_, tx[s.ix], txc[s.ix])
        net = _W(); _orig = tq
        class _Idx:                                    # tq[ix] also records ix for the wrapper
            def __getitem__(s, ix): net.ix = ix; return _orig[ix]
        tq = _Idx()
    else:
        net = HMMVote(K, emit, drift)
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    steps = epochs * (len(tr) // 2048); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    @torch.no_grad()
    def logits(ix):
        return torch.cat([net(tq[ix[i:i + 8192]], tc[ix[i:i + 8192]]) for i in range(0, len(ix), 8192)])
    best, best_state = 1e9, None
    for ep in range(epochs):
        for _ in range(len(tr) // 2048):
            ix = rng.choice(tr, 2048, replace=False)
            loss = F.binary_cross_entropy_with_logits(net(tq[ix], tc[ix]), ty[ix])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        lv = logits(va); vloss = float(F.binary_cross_entropy_with_logits(lv, ty[va])); verr = float(((lv > 0).float() != ty[va]).float().mean())
        log(f"  {run} K={K} ep {ep} val loss {vloss:.4f} val P_fail {verr:.4f}")
        if vloss < best: best, best_state, best_err = vloss, {k: v.clone() for k, v in net.state_dict().items()}, verr
    net.load_state_dict(best_state)
    full = np.zeros(len(dets), np.float32)
    for part in (tr, va, te): full[part] = logits(part).numpy()
    # logit for obs itself: flip sign where q_last = 1
    return net, full * np.where(q[:, -1] == 1, -1, 1), best_err


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--K", type=int, default=4); ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--emit", type=int, default=1); ap.add_argument("--drift", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--factorial", default=None, choices=[None, "A", "B", "AB"]); ap.add_argument("--KB", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    name = f"hmm_K{a.K}_e{a.emit}_d{a.drift}" if not a.factorial else f"fhmm_{a.factorial}_K{a.K}_KB{a.KB}"
    for run in a.runs:
        os.makedirs(f"{OUT}/{run}", exist_ok=True)
        net, logit, verr = fit(run, a.K, a.emit, a.drift, a.epochs, a.seed, log=lambda s: print(s, flush=True), factorial=a.factorial, KB=a.KB)
        np.save(f"{OUT}/{run}/{name}_logit.npy", logit); torch.save(net.state_dict(), f"{OUT}/{run}/{name}.pt")
        print(f"{run} {name}: val P_fail {verr:.4f}", flush=True)
