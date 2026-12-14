"""ml_sweep.py: exact maximum-likelihood decoding of a detector error model by a sweep in time.

For a DEM with independent error mechanisms, the optimal decision for one shot is
    argmax_L  P(L | syndrome) = sum over all error sets with that syndrome and logical parity L.
This sum is a tensor-network contraction. For a d = 3 patch it can be done exactly by sweeping
the detectors in time order: the state is the joint distribution of (parity of the still open
detectors, logical parity). An error mechanism is added once its first detector is reached; a
detector is closed (projected on its observed value) right after the last error touching it.
The open set never holds more than about one round of checks, so the state stays small.

The result is the log-likelihood ratio log P(L=1 | s) / P(L=0 | s) per shot, i.e. a soft output.
Only the DEM matters: with the right DEM this is the best any decoder can do.
"""
from collections import defaultdict
import numpy as np
import torch


def dem_errors(dem):
    """Merged list of (detectors, flips_observable, p) from a stim DEM (decompositions '^' are joined)."""
    acc = defaultdict(float)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        key = (tuple(sorted(dets)), obs)
        if not key[0] and not obs:
            continue
        q = acc[key]
        acc[key] = q * (1 - p) + p * (1 - q)          # XOR of two independent mechanisms
    return [(k[0], k[1], p) for k, p in acc.items() if p > 0]


class MLSweep:
    """The sweep runs in the Walsh-Hadamard (character) domain. There an error mechanism on detector
    set S multiplies each entry by 1 - 2p if the character overlaps S an odd number of times, so all
    errors added between two closings merge into one fixed factor table that does not depend on the
    shot. Per detector the cost is a few passes over the state: open (copy), multiply, close."""

    def __init__(self, dem, dtype=torch.float64):
        self.nd = dem.num_detectors
        self.dtype = dtype
        errs = dem_errors(dem)
        by_first = defaultdict(list)
        self.p_free = 0.0
        for dets, obs, p in errs:
            if dets:
                by_first[dets[0]].append((dets, obs, p))
            else:
                self.p_free = self.p_free * (1 - p) + p * (1 - self.p_free)
        # plan: for each detector d: new axes to open, factor table, bit to close (or None)
        self.plan, open_, self.width = [], [], 0
        for d in range(self.nd):
            new = []
            for dets, _, _ in by_first.get(d, []):
                for x in dets:
                    if x not in open_ and x not in new:
                        new.append(x)
            open_ = open_ + new
            w = len(open_)
            self.width = max(self.width, w)
            fac = None
            if by_first.get(d):
                idx = np.arange(2 ** (w + 1), dtype=np.int64)
                fac = np.ones(2 ** (w + 1))
                for dets, obs, p in by_first[d]:
                    m = (1 if obs else 0) | sum(1 << (1 + open_.index(x)) for x in dets)
                    par = np.zeros_like(idx)
                    v = idx & m
                    while v.any():
                        par ^= v & 1; v >>= 1
                    fac *= np.where(par == 1, 1 - 2 * p, 1.0)
                fac = torch.tensor(fac, dtype=dtype)
            close = None
            if d in open_:
                close = 1 + open_.index(d)
                open_ = [x for x in open_ if x != d]
            self.plan.append((len(new), fac, close))

    @torch.no_grad()
    def llr(self, dets, batch=512):
        dets = np.asarray(dets, dtype=bool)
        out = np.empty(len(dets))
        for i in range(0, len(dets), batch):
            out[i:i + batch] = self._llr(torch.from_numpy(dets[i:i + batch]))
        return out

    def _llr(self, syn):
        B = syn.shape[0]
        H = torch.ones(B, 2, dtype=self.dtype)            # transform of "no error yet": all ones
        for d, (n_new, fac, close) in enumerate(self.plan):
            for _ in range(n_new):
                H = torch.cat([H, H], dim=1)                # new detector with parity 0
            if fac is not None:
                H = H * fac
            sgn = (1 - 2 * syn[:, d].to(self.dtype)).view(B, 1, 1)
            if close is not None:
                lo = 2 ** close
                V = H.view(B, -1, 2, lo)
                H = 0.5 * (V[:, :, 0, :] + sgn * V[:, :, 1, :]).reshape(B, -1)
                H = H / H[:, :1].abs().clamp_min(1e-300)      # entry 0 is the total probability
            elif syn[:, d].any():                           # fired, but no error touches it
                H = H * (~syn[:, d]).to(self.dtype).view(B, 1)
        p0, p1 = 0.5 * (H[:, 0] + H[:, 1]), 0.5 * (H[:, 0] - H[:, 1])
        pf = self.p_free
        p0, p1 = p0 * (1 - pf) + p1 * pf, p1 * (1 - pf) + p0 * pf
        return (torch.log(p1.clamp_min(1e-300)) - torch.log(p0.clamp_min(1e-300))).numpy()
