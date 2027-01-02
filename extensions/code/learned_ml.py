"""learned_ml.py: exact maximum-likelihood decoding under a noise model that is learned from the labels.

ml_sweep.py computes P(logical | syndrome) exactly for a fixed detector error model (DEM). On ibm_berlin that
decoder is capped by its DEM: with the p_ij model it is only 1 % better than matching. Here the same exact sum is
written as a differentiable torch program, so the DEM itself can be trained by gradient descent on the
cross-entropy of the logical labels (and, optionally, on the likelihood of the syndromes).

Two extensions of a plain DEM:
  * every error mechanism keeps its own probability (round by round), so drift inside a shot is allowed;
  * a hidden noise regime k in {0..K-1} follows a Markov chain over the rounds. In regime k every mechanism of
    group g has its logit shifted by delta[k, g]. This lets the model explain bursts (leakage, TLS, cosmic rays)
    as a whole-chip state that persists for several rounds, and the sum over regimes is still exact.

The sweep is the one of ml_sweep.py (Walsh-Hadamard domain, one detector at a time), with a regime axis added.
"""
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from ml_sweep import dem_errors


def _parity_table(bits):
    t = np.zeros(2 ** bits, dtype=np.uint8)
    for b in range(bits):
        t ^= ((np.arange(2 ** bits) >> b) & 1).astype(np.uint8)
    return t


def sweep_cost(errs, order):
    pos = {d: i for i, d in enumerate(order)}
    by_first = defaultdict(list)
    for dets, _, _ in errs:
        if dets:
            by_first[min(dets, key=lambda x: pos[x])].append(dets)
    open_, tot = set(), 0
    for d in order:
        for ds in by_first.get(d, []):
            open_ |= set(ds)
        tot += 2 ** (len(open_) + 1)
        open_.discard(d)
    return tot


def greedy_order(errs, det_round):
    """Inside each round, close next the detector that leaves the fewest detectors open."""
    inc = defaultdict(list)
    for i, (ds, _, _) in enumerate(errs):
        for x in ds:
            inc[x].append(i)
    added = np.zeros(len(errs), dtype=bool); open_, order = set(), []
    rounds = defaultdict(list)
    for i, r in enumerate(det_round):
        rounds[r].append(i)
    for r in sorted(rounds):
        rem = set(rounds[r])
        while rem:
            best = None
            for d in sorted(rem):
                new = set()
                for i in inc[d]:
                    if not added[i]:
                        new |= set(errs[i][0])
                key = (len(open_ | new | {d}), len((open_ | new) - {d}))
                if best is None or key < best[0]:
                    best = (key, d, new)
            _, d, new = best
            for i in inc[d]:
                added[i] = True
            open_ |= new; open_.discard(d); order.append(d); rem.discard(d)
    return order


def elimination_order(errs, det_round, trials=300, seed=0):
    """Detector order for the sweep: rounds stay in time order (the regime chain needs that); inside a round the
    detectors are permuted by a random key on their rank in the round, the cheapest of `trials` keys is kept."""
    rounds = defaultdict(list)
    for i, r in enumerate(det_round):
        rounds[r].append(i)
    n = max(len(v) for v in rounds.values())
    rng = np.random.default_rng(seed)
    best, best_c = None, None
    for t in range(trials):
        key = np.arange(n) if t == 0 else rng.permutation(n)
        order = [x for r in sorted(rounds) for x in sorted(rounds[r], key=lambda i, r=r: key[rounds[r].index(i)])]
        c = sweep_cost(errs, order)
        if best_c is None or c < best_c:
            best, best_c = order, c
    g = greedy_order(errs, det_round)
    if sweep_cost(errs, g) < best_c:
        best = g
    return np.array(best, dtype=np.int64)


class LearnedML(nn.Module):
    def __init__(self, dem, det_round, K=1, groups=None, n_groups=1, dtype=torch.float64, chunk=48):
        """dem: stim DEM (structure + initial probabilities). det_round: round index of every detector.
        groups: group id of every merged mechanism (None: all in group 0). chunk: detectors per checkpoint."""
        super().__init__()
        if isinstance(dem, list):            # already a merged mechanism list [(dets, obs, p)], dets in 0..len(det_round)-1
            errs0 = dem
            self.nd = len(det_round)
        else:
            errs0 = dem_errors(dem)
            self.nd = dem.num_detectors
        self.K, self.dtype, self.chunk = K, dtype, chunk
        self.errs0 = errs0
        det_round = np.asarray(det_round)
        order = elimination_order(errs0, det_round)
        pos = np.empty(self.nd, dtype=np.int64); pos[order] = np.arange(self.nd)
        self.register_buffer("order", torch.tensor(order), persistent=False)
        errs = [(tuple(sorted(int(pos[x]) for x in dets)), o, p) for dets, o, p in errs0]
        det_round = det_round[order]
        self.errs = errs
        p = np.array([e[2] for e in errs]).clip(1e-6, 0.45)
        self.theta = nn.Parameter(torch.tensor(np.log(2 * p / (1 - 2 * p)), dtype=dtype))   # p = 0.5 sigmoid(theta)
        g = np.zeros(len(errs), dtype=np.int64) if groups is None else np.asarray(groups)
        self.register_buffer("grp", torch.tensor(g))
        self.delta = nn.Parameter(torch.zeros(K, n_groups, dtype=dtype))
        if K > 1:
            with torch.no_grad():
                self.delta[1:] = torch.linspace(0.5, 2.0, K - 1, dtype=dtype).view(-1, 1)
        self.trans = nn.Parameter(torch.tensor(np.log(np.full((K, K), 0.02 / max(K - 1, 1)) + np.eye(K) * 0.98),
                                               dtype=dtype))          # row-softmax: P(k -> k')
        self.init = nn.Parameter(torch.tensor([3.0] + [0.0] * (K - 1), dtype=dtype))
        # plan, as in MLSweep, but factors are built from mechanism ids at run time
        by_first, free = defaultdict(list), []
        for i, (dets, obs, _) in enumerate(errs):
            (by_first[dets[0]] if dets else free).append(i)
        self.free = torch.tensor(free, dtype=torch.long)
        self.free_obs = torch.tensor([errs[i][1] for i in free], dtype=dtype)
        self.plan, open_, self.width = [], [], 0
        ptab = None
        for d in range(self.nd):
            new = []
            for i in by_first.get(d, []):
                for x in errs[i][0]:
                    if x not in open_ and x not in new:
                        new.append(x)
            open_ = open_ + new
            w = len(open_)
            self.width = max(self.width, w)
            P, ids = None, None
            if by_first.get(d):
                if ptab is None or len(ptab) < 2 ** (w + 1):
                    ptab = _parity_table(max(w + 1, 17))
                idx = np.arange(2 ** (w + 1), dtype=np.int64)
                ids = torch.tensor(by_first[d], dtype=torch.long)
                cols = []
                for i in by_first[d]:
                    dets, obs, _ = errs[i]
                    m = (1 if obs else 0) | sum(1 << (1 + open_.index(x)) for x in dets)
                    cols.append(ptab[idx & m])
                P = torch.tensor(np.stack(cols, 1), dtype=dtype)           # [S, M_d] parity of each entry
            close = None
            if d in open_:
                close = 1 + open_.index(d)
                open_ = [x for x in open_ if x != d]
            newround = d > 0 and det_round[d] != det_round[d - 1]
            self.plan.append((len(new), P, ids, close, newround))

    # ---- model quantities -------------------------------------------------------------------------------------
    def probs(self, off=None, theta=None):
        """[M, K] probability of every mechanism in every regime; with a per-shot logit offset off [B, M]: [B, M, K].
        theta: optional external mechanism logits [M] (shared parameters, see train_uml.py)."""
        z = (self.theta if theta is None else theta).view(-1, 1) + self.delta[:, self.grp].T
        if off is not None:
            z = z.unsqueeze(0) + off.unsqueeze(-1)
        return 0.5 * torch.sigmoid(z)

    def _steps(self, H, syn, lo, hi, L, A):
        B = H.shape[0]
        for d in range(lo, hi):
            n_new, P, ids, close, newround = self.plan[d]
            if newround and self.K > 1:
                H = torch.einsum("bks,kj->bjs", H, A)
            for _ in range(n_new):
                H = torch.cat([H, H], dim=2)
            if P is not None:
                if L.dim() == 2:
                    fac = torch.exp(P @ L[ids])               # [S, K]
                    H = H * fac.T.unsqueeze(0)
                else:                                                        # per-shot model [B, M, K]
                    fac = torch.exp(torch.einsum("sm,bmk->bks", P, L[:, ids]))
                    H = H * fac
            if close is not None:
                sgn = (1 - 2 * syn[:, d].to(self.dtype)).view(B, 1, 1, 1)
                lo2 = 2 ** close
                V = H.view(B, self.K, -1, 2, lo2)
                H = 0.5 * (V[:, :, :, 0, :] + sgn * V[:, :, :, 1, :]).reshape(B, self.K, -1)
                H = H / H[:, :, :1].sum(1, keepdim=True).abs().clamp_min(1e-300)
            else:
                fired = syn[:, d].to(self.dtype).view(B, 1, 1)
                H = H * (1 - fired)
        return H

    def forward(self, syn, off=None, theta=None):
        """syn [B, nd] bool -> logit log P(L=1|s) - log P(L=0|s), [B].
        off: optional per-shot logit offset of every mechanism [B, M] (mechanism order of self.errs)."""
        B = syn.shape[0]
        syn = syn[:, self.order]
        pk = self.probs(off, theta)
        L = torch.log1p(-2 * pk)                                          # [M, K]
        A = torch.softmax(self.trans, dim=1)
        pi = torch.softmax(self.init, dim=0)
        H = pi.view(1, self.K, 1).expand(B, self.K, 2).clone()
        for lo in range(0, self.nd, self.chunk):
            hi = min(lo + self.chunk, self.nd)
            if torch.is_grad_enabled():
                H = checkpoint(self._steps, H, syn, lo, hi, L, A, use_reentrant=False)
            else:
                H = self._steps(H, syn, lo, hi, L, A)
        Ht = H.sum(1)                                                      # sum over regimes
        p0, p1 = 0.5 * (Ht[:, 0] + Ht[:, 1]), 0.5 * (Ht[:, 0] - Ht[:, 1])
        if len(self.free):
            # mechanisms that touch no detector only flip the observable; regime 0 probabilities (tiny anyway)
            pf = pk[self.free, 0] if pk.dim() == 2 else pk[:, self.free, 0]
            flip = 0.5 - 0.5 * torch.prod(1 - 2 * pf * self.free_obs, dim=-1)
            p0, p1 = p0 * (1 - flip) + p1 * flip, p1 * (1 - flip) + p0 * flip
        return torch.log(p1.clamp_min(1e-300)) - torch.log(p0.clamp_min(1e-300))


def mech_det_matrix(errs, nd, dtype=torch.float64):
    """[M, nd] sparse matrix: row m averages the detectors of mechanism m (mechanism order of errs)."""
    rows, cols, vals = [], [], []
    for i, (dets, _, _) in enumerate(errs):
        for x in dets:
            rows.append(i); cols.append(x); vals.append(1.0 / len(dets))
    return torch.sparse_coo_tensor(torch.tensor([rows, cols]), torch.tensor(vals, dtype=dtype), (len(errs), nd)).coalesce()


def project_errs(errs, keep):
    """Marginal model on the detectors with keep[i] True: every mechanism loses its other detectors, equal
    mechanisms are merged. Returns (errs in the new ids, old id of every new detector)."""
    keep = np.asarray(keep, dtype=bool)
    newid = -np.ones(len(keep), dtype=np.int64); newid[keep] = np.arange(keep.sum())
    acc = defaultdict(float)
    for dets, o, p in errs:
        d2 = tuple(sorted(int(newid[x]) for x in dets if keep[x]))
        if not d2 and not o:
            continue
        q = acc[(d2, o)]; acc[(d2, o)] = q * (1 - p) + p * (1 - q)
    return [(k[0], k[1], p) for k, p in acc.items()], np.nonzero(keep)[0]
