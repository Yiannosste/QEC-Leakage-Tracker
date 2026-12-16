"""uninet.py: one decoder for stability and memory experiments, any code size.

UniNet is GenNet+M (gennet.py) with the three parts that made StreamNet win on stability, each written so that it
does not depend on the code, its size or the experiment:
    round attention   in every block, attention over all checks of the same round (StreamNet's "streams talk").
                      Local message passing alone needs many layers to see the whole patch.
    type parity       per round, the parity of the events of all checks with no first slot (the checks of the basis
                      that is not prepared) and its running value. On a stability patch this is the product reading
                      VoteNet votes on; on a memory patch it is one more global hint. Broadcast to every check.
    parity read-out   per check logit L_c (votes summed over rounds) combined with the LDPC check-node rule
                      tanh(L/2) = prod_c tanh(L_c/2) over a learned soft set of checks, times a learned gate.
                      The set and the gate come from static error-model features only, so the network itself
                      decides, per experiment, whether the observable is a sum of evidence (memory) or a parity of
                      per-check errors (stability).
Extra per-round inputs: r/100, (T-r)/100 and the readout rotation alpha (0 for memory runs).
New parts start at zero, so a GenNet+M checkpoint (e.g. gmi2) loads and gives the same output at step 0.
residual=True: the network outputs the logit that the MWPM decision is wrong (see forward).
"""
import numpy as np, torch, torch.nn as nn
from gennet import CodeGraph, MatchFeatures, Block as GBlock  # noqa: F401

NF = 14   # 5 base + 4 matching + 2 type parity + 2 time + 1 alpha


def featurize(g: CodeGraph, dets, match, alpha=0.0):
    """dets [N, nd] -> [N, nc, T1, 14] float32."""
    F = g.featurize(dets, match)                                   # [N, C, T, 9]
    N, C, T, _ = F.shape
    xt = g.valid[:, 0] == 0                                        # checks with no first slot
    D = F[..., 0]
    P = D[:, xt].sum(1) % 2                                        # [N, T]
    q = 1 - 2 * (np.cumsum(P, 1) % 2)
    r = np.arange(T, dtype=np.float32)
    E = np.zeros((N, C, T, 5), np.float32)
    E[..., 0] = P[:, None, :]; E[..., 1] = q[:, None, :]
    E[..., 2] = r / 100; E[..., 3] = (T - 1 - r) / 100; E[..., 4] = alpha
    return np.concatenate([F, E], 3)


class UBlock(nn.Module):
    def __init__(self, h, heads=2, window=8):
        super().__init__()
        self.g = GBlock(h, heads, window, False)
        self.ratt = nn.MultiheadAttention(h, heads, batch_first=True)
        nn.init.zeros_(self.ratt.out_proj.weight); nn.init.zeros_(self.ratt.out_proj.bias)

    def forward(self, x, g):
        x = self.g(x, g)
        N, C, T, h = x.shape
        z = x.permute(0, 2, 1, 3).reshape(N * T, C, h)
        y, _ = self.ratt(z, z, z, need_weights=False)
        return x + y.reshape(N, T, C, h).permute(0, 2, 1, 3)


class UniNet(nn.Module):
    def __init__(self, hidden=48, blocks=3, heads=2, window=8, residual=False):
        super().__init__()
        self.cfg = dict(hidden=hidden, blocks=blocks, heads=heads, window=window, residual=residual)
        self.inp = nn.Linear(NF, hidden)
        self.prior = nn.Parameter(torch.tensor(3.0))
        self.stat = nn.Sequential(nn.Linear(5, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(UBlock(hidden, heads, window) for _ in range(blocks))
        self.vote = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.pool = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # parity read-out
        self.cvote = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.mask = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        self.gate = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.gate[2].weight); nn.init.constant_(self.gate[2].bias, -3.0)

    def load_gennet(self, sd):
        """Start from a GenNet+M state dict: same output as that model at step 0."""
        own = self.state_dict()
        for k, v in sd.items():
            k2 = k.replace("blocks.", "blocks.", 1)
            if k.startswith("blocks."):
                i, rest = k.split(".", 2)[1:]; k2 = f"blocks.{i}.g.{rest}"
            if k2 == "inp.weight":
                w = torch.zeros_like(own[k2]); w[:, :v.shape[1]] = v; own[k2] = w
            elif k2 in own and own[k2].shape == v.shape:
                own[k2] = v
        if self.cfg["residual"]:              # keep the learned features, restart the read-out: output = MWPM at step 0
            for k in ("vote.2.weight", "vote.2.bias", "pool.2.weight", "pool.2.bias"): own[k] = torch.zeros_like(own[k])
        self.load_state_dict(own)

    def forward(self, f, g):                   # f [N, C, T, NF]
        x = self.inp(f) + self.stat(g["static"])[None, :, None, :]
        for b in self.blocks: x = b(x, g)
        valid = g["valid"][None]
        v = self.vote(x)[..., 0] * valid
        pooled = torch.cat([x.mean((1, 2)), x[:, :, -1].mean(1)], 1)
        ref = f[:, 0, 0, 8]                                                       # MWPM decision as +-1
        out = v.sum((1, 2)) / 10 + self.pool(pooled)[:, 0] + (-self.prior if self.cfg["residual"] else self.prior * ref)
        # parity read-out over a soft set of checks
        Lc = (self.cvote(x)[..., 0] * valid).sum(2)                               # [N, C]
        m = torch.sigmoid(self.mask(g["static"]))[:, 0]                           # [C]
        fac = 1 - m[None] * (1 + torch.tanh(Lc / 2))                               # in [-1, 1]
        e = torch.prod(fac, 1).clamp(-0.98, 0.98)
        LB = -2 * torch.atanh(e)
        s = g["static"]; gin = torch.cat([s.mean(0), s.std(0)])
        out = out + torch.sigmoid(self.gate(gin))[0] * LB
        # residual=True: out is the logit that the MWPM decision is WRONG; flip it into the logit of the observable.
        # This is VoteNet's trick (predict whether a reference reading is wrong) with MWPM as the reference, so the
        # network never has to compute a long parity itself.
        return -ref * out if self.cfg["residual"] else out
