"""leak_bm.py: belief-matching that is told (or guesses) which qubits are leaked.

Belief-matching (Higgott et al. 2023) runs belief propagation on the full detector error model, hyperedges
included, and feeds the posterior error probabilities to matching. Here the BP priors change per shot:
every error mechanism that acts on qubit q in round r gets
    p_j  ->  p_j + (1 - 2 p_j) * rho * pi[q, r],
with pi from LeakFlag (leakflag.py) or from the true leakage record (oracle). Which mechanisms act on (q, r)
comes from Stim's error explanations, as in leak_matching.py. Without flags it is plain belief-matching.
"""
import numpy as np, pymatching, stim
from beliefmatching import BeliefMatching
from beliefmatching.belief_matching import iter_set_xor


class LeakBM(BeliefMatching):
    def __init__(self, circuit: stim.Circuit, max_bp_iters=20, dem=None):
        """dem: optional prior (for example Google's RL-optimized model). The (qubit, round) groups still come
        from the circuit's own error explanations, matched to the prior's hyperedges by their detector sets."""
        dem = circuit.detector_error_model(decompose_errors=True) if dem is None else dem
        super().__init__(dem, max_bp_iters=max_bp_iters)
        M = self._matrices; H = M.check_matrix.tocsc()
        hid = {frozenset(H.indices[H.indptr[j]:H.indptr[j + 1]].tolist()): j for j in range(H.shape[1])}
        # tick -> round, as in leak_matching.QubitEdgeMap
        tick, rot, r, meas = 0, {}, 0, None
        for ins in circuit.flattened():
            if ins.name == "TICK": rot[tick] = r; tick += 1
            elif ins.name in ("MR", "M"):
                qs = {t.value for t in ins.targets_copy()}
                if meas is None: meas = qs
                if qs == meas: r += 1
        rot[tick] = r; self.rounds = r
        groups = {}
        for ex in circuit.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
            dets = frozenset(t.dem_target.val for t in ex.dem_error_terms if t.dem_target.is_relative_detector_id())
            if dets not in hid: continue
            j = hid[dets]
            for loc in ex.circuit_error_locations:
                rr = min(rot.get(loc.tick_offset, r), r - 1)
                for t in loc.flipped_pauli_product: groups.setdefault((t.gate_target.value, rr), set()).add(j)
        self.groups = {k: np.array(sorted(v)) for k, v in groups.items()}
        self.priors0 = M.priors.copy()

    def _decode_one(self, syndrome):
        corr = self._bpd.decode(syndrome)
        if self._bpd.converge: return bool(((self._matrices.observables_matrix @ corr) % 2)[0])
        ps_h = 1 / (1 + np.exp(self._bpd.log_prob_ratios))
        ps_e = np.clip(self._matrices.hyperedge_to_edge_matrix @ ps_h, 1e-14, 1 - 1e-14)
        m = pymatching.Matching.from_check_matrix(self._matrices.edge_check_matrix, weights=-np.log(ps_e),
                                                 faults_matrix=self._matrices.edge_observables_matrix, use_virtual_boundary_node=True)
        return bool(m.decode(syndrome)[0])

    def decode_flags(self, D, PI=None, qubits=None, rho=0.25, thresh=0.05, gate=0.0):
        """gate > 0: use the flags of a shot only if its most confident flag exceeds gate, else plain belief-matching."""
        pred = np.zeros(len(D), bool); flagged_last = False
        for s in range(len(D)):
            if not D[s].any(): continue
            pri = self.priors0
            if PI is not None:
                qi, rs = np.nonzero(PI[s] > thresh)
                if gate > 0 and PI[s].max() <= gate: qi = rs = np.zeros(0, int)
                if len(qi):
                    pri = self.priors0.copy()
                    for i, r in zip(qi, rs):
                        j = self.groups.get((qubits[i], r))
                        if j is not None: pri[j] = pri[j] + (1 - 2 * pri[j]) * rho * PI[s, i, r]
            if PI is not None and (len(qi) or flagged_last):
                self._bpd.update_channel_probs(np.clip(pri, 1e-12, 0.5 - 1e-6)); flagged_last = len(qi) > 0
            pred[s] = self._decode_one(D[s].astype(np.uint8))
        return pred


if __name__ == "__main__":
    import sys, time, torch
    from gennet import CodeGraph
    from leakflag import QubitGraph, load
    from leaky_sampler import LeakySampler, memory_circuit
    torch.set_num_threads(4); net, _ = load(sys.argv[1] if len(sys.argv) > 1 else "../models/lf1.pt")
    for i, (d, T, pL) in enumerate([(3, 10, 2e-3), (5, 10, 0), (5, 10, 2e-3), (5, 20, 1e-3)]):
        c = memory_circuit(d, T, 3e-3); D, O, L = LeakySampler(c).sample(2000, pL, 10, seed=5 * 10**6 + i); O = O[:, 0]
        g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g)
        with torch.no_grad(): PI = torch.sigmoid(net(torch.from_numpy(g.featurize(D)), g.tensors(), torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure), T)).numpy()
        bm = LeakBM(c); t0 = time.time()
        f_bm = (bm.decode_flags(D) != O).sum(); t1 = time.time()
        out = f"d{d} T{T} pL{pL:g}: BM {f_bm}"
        for rho in (0.15, 0.25, 0.5):
            out += f"  LeakBM(rho{rho}) {(bm.decode_flags(D, PI, qg.qubits, rho, 0.05) != O).sum()}"
        if pL > 0: out += f"  oracleBM {(bm.decode_flags(D, L.astype(np.float32), np.arange(c.num_qubits), 0.25, 0.05) != O).sum()}"
        print(out + f"  ({(t1 - t0) / len(D) * 1e3:.1f} ms/shot BM)", flush=True)
