"""aqnet.py: an AlphaQubit-style recurrent transformer (Bausch et al., Nature 2024), scaled to a d = 3 patch.

Same recipe as AlphaQubit, small:
    * one token per stabilizer (8 here), carried as a recurrent state through the rounds;
    * each round: state <- 0.707 * (state + embedding of this round's inputs), then a "syndrome transformer"
      (self-attention across stabilizers with a learned pairwise attention bias, then a gated MLP), repeated
      `layers` times;
    * causal in time (no look-ahead), read-out after the last round: mean-pool the tokens, MLP, one logit.
Inputs per stabilizer and round: detection event, validity, running measured value (+-1), alpha.
It does not get the product stream or the parity read-out of StreamNet: those are ideas of this work.
Features come from streamnet.featurize (streams 0..7 only).
"""
import torch, torch.nn as nn


class SyndromeLayer(nn.Module):
    def __init__(self, h, heads, S=8):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h); self.o = nn.Linear(h, h)
        self.bias = nn.Parameter(torch.zeros(heads, S, S))
        self.ff1 = nn.Linear(h, 4 * h); self.ff2 = nn.Linear(2 * h, h)

    def forward(self, x):                      # x [N, S, h]
        N, S, h = x.shape; H = self.heads
        q, k, v = self.qkv(self.n1(x)).view(N, S, 3, H, h // H).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / (h // H) ** 0.5 + self.bias, -1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(N, S, h))
        g, u = self.ff1(self.n2(x)).chunk(2, -1)
        return x + self.ff2(torch.nn.functional.gelu(g) * u)


class AQNet(nn.Module):
    def __init__(self, hidden=64, layers=3, heads=4, n_in=4):
        super().__init__()
        self.cfg = dict(hidden=hidden, layers=layers, heads=heads, n_in=n_in)
        self.inp = nn.Linear(n_in, hidden); self.emb = nn.Parameter(0.1 * torch.randn(8, hidden))
        self.last = nn.Linear(n_in, hidden)    # separate embedding for the final round (as AlphaQubit)
        self.layers = nn.ModuleList(SyndromeLayer(hidden, heads) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, f):                      # f [N, 9, T+1, 6] from streamnet.featurize
        x_in = f[:, :8, :, [0, 1, 2, 5]]       # event, validity, running value, alpha
        N, S, R, _ = x_in.shape
        s = torch.zeros(N, S, self.emb.shape[1])
        for r in range(R):
            e = (self.last if r == R - 1 else self.inp)(x_in[:, :, r]) + self.emb
            s = 0.707 * (s + e)
            for l in self.layers: s = l(s)
        return self.head(s.mean(1))[:, 0]
