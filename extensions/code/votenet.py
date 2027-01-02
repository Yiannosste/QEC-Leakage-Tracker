"""votenet.py: the "reliability-weighted vote" decoder for stability experiments.

Idea (see extensions/notes/02_mapping.md). In an X-type stability experiment the logical outcome is the product
of the X-check outcomes in the last round. Its true value is fixed, so the T rounds are T noisy readings of one
bit: a repetition code in time. The detection events give every reading relative to the first one,
    q_r = s_r xor s_0,   r = 0..T-1,
so the decoder only has to decide s_0, i.e. vote. On hardware the readings are far from i.i.d.: their error rate
drifts and comes in bursts (leakage-like states). The right vote weights each round by how reliable it is, and
the reliability has to be inferred from the individual checks. This file does that with a small bidirectional
recurrent network: per round it sees the 8 detection bits, the running parity q_r and each X check's own
running value, and it outputs one signed vote per round; the logit is the sum of the votes.

Target: y = obs xor q_{T-1} = s_0 (was the first reading wrong?). Prediction of obs = [logit > 0] xor q_{T-1}.
"""
import numpy as np, torch, torch.nn as nn
from common import X_TYPE, detector_layout, T_of

XI = sorted(X_TYPE)


def featurize(dets, run, variant="full"):
    """dets [N, nd] bool -> (F [N, T+1, C] float32, qlast [N] bool).
    Channels: 8 detection bits | 8 validity bits | q_r as +-1 (0 where undefined) | 6 per-check running values
    (+-1) | round index r/100 | 1 - r/T ... variant 'det' keeps only the first 16 + positions (ablation)."""
    T = T_of(run); L = detector_layout(run); N = len(dets)
    D = np.zeros((N, 8, T + 1), np.float32); D[:, L[:, 0], L[:, 1]] = dets
    V = np.zeros((8, T + 1), np.float32); V[L[:, 0], L[:, 1]] = 1
    cx = np.cumsum(D[:, XI, :], axis=2) % 2            # each X check's value relative to round 0 (rounds 0..T-1)
    q = cx.sum(1) % 2                                   # [N, T+1]; slot T repeats T-1 (no X detector there)
    qlast = q[:, T - 1].astype(bool)
    pm = lambda a: 1 - 2 * a
    live = np.ones(T + 1, np.float32); live[T] = 0
    pos = np.arange(T + 1, dtype=np.float32)
    chans = [D.transpose(0, 2, 1), np.broadcast_to(V.T, (N, T + 1, 8))]
    if variant in ("full", "noq"):
        chans.append((pm(cx) * live).transpose(0, 2, 1))
    if variant in ("full", "nocx"):
        chans.append((pm(q) * live)[:, :, None])
    chans.append(np.broadcast_to((pos / 100)[None, :, None], (N, T + 1, 1)))
    chans.append(np.broadcast_to(((T - pos) / 100)[None, :, None], (N, T + 1, 1)))
    return np.concatenate(chans, axis=2).astype(np.float32), qlast


def n_channels(variant="full"):
    return 16 + (6 if variant in ("full", "noq") else 0) + (1 if variant in ("full", "nocx") else 0) + 2


class VoteNet(nn.Module):
    def __init__(self, c_in, hidden=96, layers=2, n_cond=0, dropout=0.0, pool="sum", parity=False):
        """parity=True: the network also casts one vote per round for each X check's own first-round error and the
        six summed votes are combined with the parity rule tanh(L/2) = prod tanh(L_c/2) (see streamnet.py):
        logit = L_product + boxplus(L_1..L_6)."""
        super().__init__()
        self.cfg = dict(c_in=c_in, hidden=hidden, layers=layers, n_cond=n_cond, dropout=dropout, pool=pool, parity=parity)
        self.parity = parity
        self.inp = nn.Sequential(nn.Linear(c_in + n_cond, hidden), nn.ReLU())
        self.rnn = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.vote = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 7 if parity else 1))
        self.pool = pool
        self.n_cond = n_cond

    def forward(self, x, cond=None):
        if self.n_cond:
            x = torch.cat([x, cond[:, None, :].expand(-1, x.shape[1], -1)], dim=2)
        h, _ = self.rnn(self.inp(x))
        v = self.vote(h)
        if not self.parity:
            return v[:, :, 0].sum(1) if self.pool == "sum" else v[:, :, 0].mean(1)
        L = v.sum(1)                                                     # [N, 7]: product vote, then one per X check
        e = torch.prod(-torch.tanh(L[:, 1:] / 2), dim=1).clamp(-1 + 1e-6, 1 - 1e-6)
        return L[:, 0] - 2 * torch.atanh(e)
