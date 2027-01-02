"""leak_matching.py: matching that is told (or guesses) which qubits are leaked.

A leaked qubit is a randomising qubit: every error mechanism that acts on it in that round becomes likely. Given a
probability pi[q, r] that qubit q is leaked in round r, I raise the probability of exactly those matching edges,
    p_e  ->  p_e + (1 - 2 p_e) * rho * pi[q, r],
decode with MWPM, and put the edges back. Which edges belong to (q, r) comes from Stim's own error explanations
(circuit.explain_detector_error_model_errors), so this works for any circuit, any distance.
Hyperedges (Y errors, hooks) are split into matching edges the same way pymatching decomposes them.

    oracle      pi = the true leakage record of the simulator: the best a "flag + matching" decoder can do
    learned     pi from a network that sees only the detection events (leakflag.py)
"""
import itertools
import numpy as np, pymatching, stim


class QubitEdgeMap:
    def __init__(self, circuit: stim.Circuit):
        self.circuit = circuit
        dem = circuit.detector_error_model(decompose_errors=True)
        self.m = pymatching.Matching.from_detector_error_model(dem)
        self.base, self.edge_set = {}, set()
        for u, v, dd in self.m.edges():
            v = -1 if v is None else v
            self.base[(u, v)] = (dd["error_probability"], dd["fault_ids"]); self.edge_set.add((u, v))
        # tick -> round: a round ends at every MR / M of the measure qubits
        flat = circuit.flattened(); tick, round_of_tick, r = 0, {}, 0
        meas = None
        for ins in flat:
            if ins.name == "TICK": round_of_tick[tick] = r; tick += 1
            elif ins.name in ("MR", "M"):
                qs = {t.value for t in ins.targets_copy()}
                if meas is None: meas = qs
                if qs == meas: r += 1
        round_of_tick[tick] = r
        self.rounds = r; self.nq = circuit.num_qubits
        groups = {}
        for ex in circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
            dets = sorted(t.dem_target.val for t in ex.dem_error_terms if t.dem_target.is_relative_detector_id())
            edges = self._split(dets)
            if edges is None: continue
            for loc in ex.circuit_error_locations:
                rr = min(round_of_tick.get(loc.tick_offset, self.rounds), self.rounds - 1)
                for t in loc.flipped_pauli_product:
                    groups.setdefault((t.gate_target.value, rr), set()).update(edges)
        self.groups = {k: sorted(v) for k, v in groups.items()}

    def _edge(self, a, b):
        e = (min(a, b), max(a, b)) if b >= 0 else (a, -1)
        if b >= 0 and e not in self.edge_set and (e[1], e[0]) in self.edge_set: e = (e[1], e[0])
        return e if e in self.edge_set else None

    def _split(self, dets):
        if len(dets) == 0: return []
        if len(dets) == 1: e = self._edge(dets[0], -1); return [e] if e else None
        if len(dets) == 2:
            e = self._edge(dets[0], dets[1])
            if e: return [e]
        if len(dets) > 4: return None
        for k in range(1, len(dets)):                       # two parts: pairs and/or boundary singles
            for part in itertools.combinations(dets, k):
                rest = [x for x in dets if x not in part]
                a, b = self._split(list(part)) if len(part) <= 2 else None, self._split(rest) if len(rest) <= 2 else None
                if a is not None and b is not None and len(part) <= 2 and len(rest) <= 2: return a + b
        return None


class ReweightMatcher:
    def __init__(self, qmap: QubitEdgeMap):
        self.q = qmap; self.m = qmap.m

    def _set(self, e, p):
        u, v = e; fid = self.q.base[e][1]; p = min(max(p, 1e-12), 0.5 - 1e-6)
        if v < 0: self.m.add_boundary_edge(u, fault_ids=fid, weight=np.log((1 - p) / p), error_probability=p, merge_strategy="replace")
        else: self.m.add_edge(u, v, fault_ids=fid, weight=np.log((1 - p) / p), error_probability=p, merge_strategy="replace")

    def decode(self, D, PI, qubits, rho=0.5, thresh=0.05):
        """D [N, nd] bool; PI [N, len(qubits), rounds] leak probabilities of the listed qubits. Returns [N] bool."""
        pred = np.zeros(len(D), bool)
        for s in range(len(D)):
            if not D[s].any(): continue
            qi, rs = np.nonzero(PI[s] > thresh)
            newp = {}
            for i, r in zip(qi, rs):
                for e in self.q.groups.get((qubits[i], r), ()):
                    p0 = newp.get(e, self.q.base[e][0]); newp[e] = p0 + (1 - 2 * p0) * rho * PI[s, i, r]
            for e, p in newp.items(): self._set(e, p)
            pred[s] = bool(self.m.decode(D[s])[0])
            for e in newp: self._set(e, self.q.base[e][0])
        return pred


if __name__ == "__main__":
    import time
    from leaky_sampler import LeakySampler, memory_circuit
    for d, T, pL in [(3, 10, 2e-3), (5, 10, 1e-3), (5, 10, 2e-3), (7, 10, 2e-3)]:
        c = memory_circuit(d, T, 3e-3); s = LeakySampler(c); D, O, L = s.sample(4000, pL, 10, seed=5); O = O[:, 0]
        t0 = time.time(); qm = QubitEdgeMap(c); rm = ReweightMatcher(qm); tb = time.time() - t0
        qs = np.arange(c.num_qubits); mw = (qm.m.decode_batch(D)[:, 0] != O).mean()
        for rho in (0.25, 0.5):
            t0 = time.time(); orc = (rm.decode(D, L.astype(np.float32), qs, rho=rho) != O).mean()
            print(f"d{d} T{T} pL{pL} rho{rho}: MWPM {mw:.4f}  oracle {orc:.4f}  ({(time.time() - t0) / len(D) * 1e3:.2f} ms/shot, map {tb:.1f}s)", flush=True)
