"""streamnet.py: per-check streams with message passing and a parity ("box-plus") read-out.

Why a second network (see notes/03_two_estimators.md). The bit to decide is s_0 = xor over the six X checks of
the first-round measurement error of each check. There are two ways to estimate it:
    A  vote of products: build the product reading q_r in every round and vote over rounds. Immune to data
       errors (they flip two X checks at once), but the product of six noisy outcomes is very noisy when
       single-check measurement errors are frequent (rotated readout).
    B  product of votes: estimate each check's own first-round error from its own running value, then combine
       the six estimates with the parity rule tanh(L/2) = prod_c tanh(L_c/2), the check-node rule of LDPC
       decoding. Robust to measurement noise, but each check's value is scrambled by data errors over time.
VoteNet (votenet.py) is built around A. StreamNet keeps one recurrent stream per check plus one for the product,
lets the streams exchange messages in every layer (attention over the 9 streams of a round), and reads out
    logit = L_A + boxplus(L_1 .. L_6).

Streams: 0..7 = checks (X checks at XI, Z checks at ZI), 8 = product. Per round each stream sees
[event bit, validity, own running value (+-1), r/100, (T-r)/100, alpha] plus a learned stream embedding.
"""
import numpy as np, torch, torch.nn as nn
from common import X_TYPE, detector_layout, T_of

XI = sorted(X_TYPE)


def featurize(dets, run, alpha=0.0):
    """dets [N, nd] bool -> (F [N, 9, T+1, 6] float32, qlast [N] bool)."""
    T = T_of(run); L = detector_layout(run); N = len(dets)
    D = np.zeros((N, 8, T + 1), np.float32); D[:, L[:, 0], L[:, 1]] = dets
    V = np.zeros((8, T + 1), np.float32); V[L[:, 0], L[:, 1]] = 1
    C = np.cumsum(D, axis=2) % 2                                   # running value of every check
    P = D[:, XI, :].sum(1) % 2; q = C[:, XI, :].sum(1) % 2         # product stream: event = parity flip, value = q_r
    live = np.ones(T + 1, np.float32); live[T] = 0                 # X checks and the product have no slot T
    Vx = V.copy(); Vp = live.copy(); Vp[0] = 0
    ev = np.concatenate([D, P[:, None, :]], 1)                     # [N, 9, T+1]
    val = np.broadcast_to(np.concatenate([Vx, Vp[None]], 0)[None], (N, 9, T + 1))
    run_v = np.concatenate([1 - 2 * C, (1 - 2 * q)[:, None, :]], 1)
    mask = np.ones((9, T + 1), np.float32); mask[XI + [8], T] = 0
    run_v = run_v * mask[None]
    pos = np.arange(T + 1, dtype=np.float32)
    F = np.stack([ev, val, run_v, np.broadcast_to(pos / 100, (N, 9, T + 1)), np.broadcast_to((T - pos) / 100, (N, 9, T + 1)),
                  np.full((N, 9, T + 1), alpha, np.float32)], axis=3).astype(np.float32)
    return F, q[:, T - 1].astype(bool)


class Block(nn.Module):
    def __init__(self, h, heads=2, att=True):
        super().__init__(); self.use_att = att
        self.rnn = nn.GRU(h, h // 2, 1, batch_first=True, bidirectional=True)
        self.att = nn.MultiheadAttention(h, heads, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h)); self.n3 = nn.LayerNorm(h)

    def forward(self, x):                      # x [N, S, T, h]
        N, S, T, h = x.shape
        y, _ = self.rnn(x.reshape(N * S, T, h)); x = self.n1(x + y.reshape(N, S, T, h))
        if self.use_att:                       # att=False is the ablation "streams do not talk"
            z = x.permute(0, 2, 1, 3).reshape(N * T, S, h); y, _ = self.att(z, z, z, need_weights=False)
            x = self.n2(x + y.reshape(N, T, S, h).permute(0, 2, 1, 3))
        return self.n3(x + self.ff(x))


class StreamNet(nn.Module):
    def __init__(self, hidden=48, blocks=2, heads=2, readout="both", att=True):
        super().__init__()
        self.cfg = dict(hidden=hidden, blocks=blocks, heads=heads, readout=readout, att=att)
        self.inp = nn.Linear(6, hidden); self.emb = nn.Parameter(0.1 * torch.randn(9, hidden))
        self.blocks = nn.ModuleList(Block(hidden, heads, att) for _ in range(blocks))
        self.vote = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.readout = readout

    def votes(self, f):
        """Per-round votes [N, 9, T+1]: the evidence each stream adds in each round for "my first reading was wrong"."""
        x = self.inp(f) + self.emb[None, :, None, :]
        for b in self.blocks: x = b(x)
        return self.vote(x)[..., 0]

    def forward(self, f):                      # f [N, 9, T+1, 6]
        L = self.votes(f).sum(2)               # [N, 9]: one logit per stream ("this stream's first reading was wrong")
        LA = L[:, 8]
        e = torch.prod(-torch.tanh(L[:, XI] / 2), dim=1).clamp(-1 + 1e-6, 1 - 1e-6)   # E[(-1)^xor]
        LB = -2 * torch.atanh(e)
        if self.readout == "A": return LA
        if self.readout == "B": return LB
        return LA + LB
