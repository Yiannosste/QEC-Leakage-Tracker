"""prior_net.py: a small network that reads the whole syndrome and returns a per-shot shift of the noise model.

Output u[b, check, round], one number per detector. Mechanism m gets the logit shift mean(u over its detectors).
The shifted model is then decoded exactly by learned_ml.LearnedML, so the network only has to say WHERE the noise
was unusual in this shot (a leaked qubit, a burst, a drifting check); the logic of the code stays exact.
Non-causal (offline): dilated convolutions in time, both directions, checks mixed at every layer.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dil, dilation=dil)
        self.mix = nn.Conv1d(c, c, 1)
        self.norm = nn.GroupNorm(1, c)

    def forward(self, x):
        return x + self.mix(torch.nn.functional.gelu(self.conv(self.norm(x))))


class PriorNet(nn.Module):
    def __init__(self, n_checks, hidden=64, dils=(1, 2, 4, 8, 1), extra=0):
        super().__init__()
        self.n = n_checks
        self.inp = nn.Conv1d(2 * n_checks + extra, hidden, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(hidden, d) for d in dils])
        self.out = nn.Conv1d(hidden, n_checks, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, grid, mask):
        """grid [B, n_checks, R], mask [B, n_checks (+extra), R] float -> u [B, n_checks, R]."""
        h = self.inp(torch.cat([grid, mask], 1))
        return self.out(self.blocks(h))


def to_grid(syn, layout, n_checks, R):
    """syn [B, nd] -> grid [B, n_checks, R]; layout [nd, 2] = (check, round)."""
    B = syn.shape[0]
    g = torch.zeros(B, n_checks * R, dtype=torch.float32)
    flat = torch.as_tensor(layout[:, 0] * R + layout[:, 1])
    g[:, flat] = syn.float()
    m = torch.zeros(n_checks * R); m[flat] = 1
    return g.view(B, n_checks, R), m.view(1, n_checks, R).expand(B, -1, -1), flat
