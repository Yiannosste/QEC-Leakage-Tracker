"""gennet.py: a leakage-aware decoder whose weights do not depend on the code size.

StreamNet (streamnet.py) has one learned embedding per check of the d = 3 patch, so it only runs on that patch.
GenNet keeps its idea (one recurrent stream per check, streams that talk, evidence summed into a logit) but makes
every part local and shared:
    space  message passing between neighbouring checks. Two checks are neighbours when one error of the detector
           error model flips both. Messages are averaged per direction sector (8 sectors of 45 degrees), so a message
           depends on the sender's state and on where it sits, never on which check it is. So the same weights run on d = 3, 5, 7, ... and on any chip layout.
    time   a bidirectional GRU per check plus self-attention over rounds inside a sliding window of +-W rounds.
           The window keeps the cost linear in T and is what a real-time version needs (causal=True uses only the
           past).
    input  per check and round: event bit, validity, the check's running value, first / last slot flags.
           Per check (static, from the error model): boundary weight, observable weight, has first / last slot,
           number of neighbours. Nothing tells the network where leakage is; it has to see it in the events.
    output one vote per check and round, summed, plus a small term from the pooled state.
A CodeGraph holds everything the network needs to know about one experiment (code, size and duration).
"""
import numpy as np, torch, torch.nn as nn, stim
from collections import defaultdict


class CodeGraph:
    def __init__(self, dem: stim.DetectorErrorModel, coords=None):
        """coords [nd, 3] (x, y, t) per detector; default: the DEM's own detector coordinates."""
        if coords is None:
            cd = dem.get_detector_coordinates(); coords = np.array([cd[i][:3] for i in range(dem.num_detectors)], float)
        coords = np.asarray(coords, float)
        xy = [tuple(np.round(c[:2], 3)) for c in coords]
        keys = sorted(set(xy)); cid = {k: i for i, k in enumerate(keys)}
        t = coords[:, 2]; slots = np.round(t - t.min()).astype(int)
        self.nc, self.T1 = len(keys), int(slots.max()) + 1
        self.det_check = np.array([cid[k] for k in xy]); self.det_slot = slots
        self.valid = np.zeros((self.nc, self.T1), np.float32); self.valid[self.det_check, self.det_slot] = 1
        pos = np.array(keys, float)
        # neighbours and static weights from the undecomposed error model
        pair, bnd, obsw, tot = set(), np.zeros(self.nc), np.zeros(self.nc), np.zeros(self.nc)
        for e in dem.flattened():
            if e.type != "error": continue
            p = e.args_copy()[0]; ds = [x.val for x in e.targets_copy() if x.is_relative_detector_id()]
            ob = any(x.is_logical_observable_id() for x in e.targets_copy())
            cs = sorted(set(self.det_check[ds].tolist()))
            for c in cs:
                tot[c] += p; obsw[c] += p * ob
                if len(cs) == 1: bnd[c] += p
            for a in cs:
                for b in cs:
                    if a != b: pair.add((a, b))
        src, dst = map(np.array, zip(*sorted(pair))) if pair else (np.zeros(0, int), np.zeros(0, int))
        rel = pos[src] - pos[dst]
        scale = np.median(np.linalg.norm(rel, axis=1)) if len(rel) else 1.0
        self.src, self.dst, self.rel = src, dst, (rel / scale).astype(np.float32)
        deg = np.bincount(dst, minlength=self.nc)
        # neighbours sorted into 8 direction sectors: A[k, c, c'] = 1 / indeg(c) if c' sits in sector k as seen from c
        ang = np.arctan2(rel[:, 1], rel[:, 0]) if len(rel) else np.zeros(0)
        sec = np.floor((ang + np.pi + np.pi / 8) / (np.pi / 4)).astype(int) % 8
        A = np.zeros((8, self.nc, self.nc), np.float32)
        A[sec, dst, src] = 1.0 / np.maximum(deg, 1)[dst]
        self.A = A
        tot = np.maximum(tot, 1e-12)
        self.static = np.stack([bnd / tot, obsw / tot, self.valid[:, 0], self.valid[:, -1], deg / 8.0], 1).astype(np.float32)
        self.indeg = np.maximum(deg, 1).astype(np.float32)

    def featurize(self, dets, match=None):
        """dets [N, nd] bool -> [N, nc, T1, 5] float32; with match = (H, mwpm) from MatchFeatures -> [N, nc, T1, 9]."""
        N = len(dets)
        D = np.zeros((N, self.nc, self.T1), np.float32); D[:, self.det_check, self.det_slot] = dets
        C = 1 - 2 * (np.cumsum(D, axis=2) % 2)
        V = np.broadcast_to(self.valid[None], D.shape)
        first = np.zeros(self.T1, np.float32); first[0] = 1; last = np.zeros(self.T1, np.float32); last[-1] = 1
        F = np.stack([D, V, C * V, np.broadcast_to(first, D.shape), np.broadcast_to(last, D.shape)], 3).astype(np.float32)
        if match is None: return F
        H, pred = match
        M = np.zeros((N, self.nc, self.T1, 4), np.float32); M[:, self.det_check, self.det_slot, :3] = H
        M[..., 3] = (2 * pred.astype(np.float32) - 1)[:, None, None]
        return np.concatenate([F, M], 3)

    def tensors(self):
        return dict(static=torch.from_numpy(self.static), src=torch.from_numpy(self.src), dst=torch.from_numpy(self.dst),
                    rel=torch.from_numpy(self.rel), indeg=torch.from_numpy(self.indeg), valid=torch.from_numpy(self.valid),
                    A=torch.from_numpy(self.A))


class MatchFeatures:
    """Per-detector hints from minimum-weight perfect matching on the leak-free error model (pymatching).
    For every shot: is the detector touched by the matching correction, does a correction edge at it flip the logical
    observable, is it matched to the boundary; plus the MWPM decision itself. GenNet+M starts from the MWPM decision
    and learns when to overturn it, which is cheap to learn and keeps the network local and size-independent."""
    def __init__(self, dem):
        import pymatching
        self.m = pymatching.Matching.from_detector_error_model(dem)
        self.obs = {}
        for u, v, dd in self.m.edges():
            v = -1 if v is None else v
            self.obs[(min(u, v), max(u, v))] = bool(dd["fault_ids"])
        self.nd = dem.num_detectors

    def __call__(self, dets):
        """dets [N, nd] -> (H [N, nd, 3] float32, mwpm [N] bool)."""
        N = len(dets); H = np.zeros((N, self.nd + 1, 3), np.float32)
        pred = self.m.decode_batch(dets)[:, 0].astype(bool)
        for i in range(N):
            if not dets[i].any(): continue
            E = self.m.decode_to_edges_array(dets[i])
            for u, v in E:
                ob = self.obs.get((min(u, v), max(u, v)), False)
                for x in (u, v):
                    H[i, x, 0] = 1; H[i, x, 1] = max(H[i, x, 1], ob)
                    if u == -1 or v == -1: H[i, x, 2] = 1
        return H[:, :self.nd], pred


class Block(nn.Module):
    def __init__(self, h, heads=2, window=8, causal=False):
        super().__init__(); self.window, self.causal = window, causal
        self.msg = nn.Linear(h, h // 2); self.upd = nn.Linear(h + 8 * (h // 2), h); self.n0 = nn.LayerNorm(h)
        self.rnn = nn.GRU(h, h if causal else h // 2, 1, batch_first=True, bidirectional=not causal)
        self.n1 = nn.LayerNorm(h)
        self.att = nn.MultiheadAttention(h, heads, batch_first=True); self.n2 = nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h)); self.n3 = nn.LayerNorm(h)
        self._mask = {}

    def mask(self, T, dev):
        if T not in self._mask:
            i = torch.arange(T); dlt = i[None, :] - i[:, None]          # key - query
            bad = dlt.abs() > self.window
            if self.causal: bad |= dlt > 0
            self._mask[T] = bad
        return self._mask[T].to(dev)

    def forward(self, x, g):                   # x [N, C, T, h]
        N, C, T, h = x.shape
        # space: messages from neighbours, kept apart by direction (8 sectors), so the update knows where each came from
        m = self.msg(x)                                                            # [N, C, T, h/2]
        agg = torch.einsum("kcd,ndth->ncthk", g["A"], m).reshape(N, C, T, -1)      # [N, C, T, 8 h/2]
        x = self.n0(x + self.upd(torch.cat([x, agg], -1)))
        # time: recurrent stream per check, then windowed attention over rounds
        y, _ = self.rnn(x.reshape(N * C, T, h)); x = self.n1(x + y.reshape(N, C, T, h))
        z = x.reshape(N * C, T, h); y, _ = self.att(z, z, z, attn_mask=self.mask(T, x.device), need_weights=False)
        x = self.n2(x + y.reshape(N, C, T, h))
        return self.n3(x + self.ff(x))


class GenNet(nn.Module):
    def __init__(self, hidden=48, blocks=3, heads=2, window=8, causal=False, match=False):
        super().__init__()
        self.cfg = dict(hidden=hidden, blocks=blocks, heads=heads, window=window, causal=causal, match=match)
        self.inp = nn.Linear(9 if match else 5, hidden)
        if match: self.prior = nn.Parameter(torch.tensor(3.0)); self.stat = nn.Sequential(nn.Linear(5, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(Block(hidden, heads, window, causal) for _ in range(blocks))
        self.vote = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.pool = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, f, g):                   # f [N, C, T, 5], g = CodeGraph.tensors()
        x = self.inp(f) + self.stat(g["static"])[None, :, None, :]
        for b in self.blocks: x = b(x, g)
        v = self.vote(x)[..., 0] * g["valid"][None]
        pooled = torch.cat([x.mean((1, 2)), x[:, :, -1].mean(1)], 1)
        out = v.sum((1, 2)) / 10 + self.pool(pooled)[:, 0]
        if self.cfg["match"]: out = out + self.prior * f[:, 0, 0, 8]          # start from the MWPM decision
        return out
