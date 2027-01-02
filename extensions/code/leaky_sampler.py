"""leaky_sampler.py: shots with leakage from ANY Stim circuit, by frame simulation.

Stim has no leakage, so I add it on top of the ordinary Pauli noise with stim.FlipSimulator:
    * every qubit (data or measure) leaks with probability p_L per round and returns with probability 1/tau per round;
    * while a qubit is leaked it gets a uniformly random Pauli at every TICK. So every gate it takes part in kicks
      its partner at random, the checks next to a leaked data qubit read random values, and a leaked measure qubit
      reads random values and spreads errors to its data qubits;
    * on return it keeps the last random Pauli, which is the usual "returns in a random state" model.
A round ends at every M / MR that measures the measure qubits. The final data readout is not a round.

usage: from leaky_sampler import LeakySampler; s = LeakySampler(circuit); dets, obs, leak = s.sample(n, pL, tau, seed)
       leak is [n, num_qubits, rounds] bool, the true leakage record (for oracle baselines only).
"""
import numpy as np, stim


def _qubits(ins):
    return [t.value for t in ins.targets_copy() if t.is_qubit_target]


class LeakySampler:
    def __init__(self, circuit: stim.Circuit, leak_measure=True):
        self.circuit = circuit
        self.flat = list(circuit.flattened())
        ms = [i for i, ins in enumerate(self.flat) if ins.name in ("M", "MR")]
        first = set(_qubits(self.flat[ms[0]]))
        self.round_end = [i for i in ms if set(_qubits(self.flat[i])) == first]
        self.measure_q = sorted(first)
        self.nq = circuit.num_qubits
        used = set()
        for ins in self.flat:
            used.update(_qubits(ins))
        self.data_q = sorted(used - first)
        self.leakable = np.zeros(self.nq, bool); self.leakable[self.data_q] = True
        if leak_measure: self.leakable[self.measure_q] = True
        self.rounds = len(self.round_end)
        self.started_at = next(i for i, ins in enumerate(self.flat) if ins.name == "TICK")

    def sample(self, n, pL, tau=10.0, seed=None, pL_measure=None, legacy=False):
        """legacy=True reproduces the sets made before 15 Dec 2026. Back then the batch was not padded to a multiple
        of 64, and Stim's FlipSimulator then skips the leak Paulis for the shots after the last full 64-shot word
        (for 20 000 shots: the last 32 get no leakage noise, though their leak record says otherwise)."""
        rng = np.random.default_rng(seed)
        n_out = n
        if not legacy: n = -(-n // 64) * 64
        sim = stim.FlipSimulator(batch_size=n, num_qubits=self.nq, disable_stabilizer_randomization=True,
                                 seed=int(rng.integers(2**62)))
        pm = pL if pL_measure is None else pL_measure
        p_leak = np.where(np.isin(np.arange(self.nq), self.measure_q), pm, pL) * self.leakable
        leaked = np.zeros((self.nq, n), bool)
        rec = np.zeros((n, self.nq, self.rounds), bool)
        r = 0; ends = set(self.round_end)
        for i, ins in enumerate(self.flat):
            if ins.name == "TICK" and i >= self.started_at and r < self.rounds and leaked.any():
                sim.broadcast_pauli_errors(pauli="X", mask=leaked, p=0.5)
                sim.broadcast_pauli_errors(pauli="Z", mask=leaked, p=0.5)
            if i == self.started_at and pL > 0:   # leakage update for round 0
                leaked = self._step(leaked, p_leak, tau, rng)
            sim.do(ins)
            if i in ends:
                rec[:, :, r] = leaked.T; r += 1
                if pL > 0 and r < self.rounds:
                    leaked = self._step(leaked, p_leak, tau, rng)
                    # measure qubits are reset right after M / MR: a qubit that is still leaked stays leaked
        dets = sim.get_detector_flips().T.astype(bool)
        obs = sim.get_observable_flips().T.astype(bool)
        return dets[:n_out], obs[:n_out], rec[:n_out]

    @staticmethod
    def _step(leaked, p_leak, tau, rng):
        u = rng.random(leaked.shape)
        stay = leaked & (u >= 1.0 / tau)
        new = ~leaked & (u < p_leak[:, None])
        return stay | new


def memory_circuit(d, rounds, p, basis="z"):
    """Rotated surface-code memory with uniform circuit-level depolarising noise p (same as Lange et al.)."""
    return stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=d, rounds=rounds,
                                  after_clifford_depolarization=p, after_reset_flip_probability=p,
                                  before_measure_flip_probability=p, before_round_data_depolarization=p)


if __name__ == "__main__":
    import time, pymatching
    for d in (3, 5, 7):
        c = memory_circuit(d, 10, 2e-3); s = LeakySampler(c)
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        for pL in (0, 1e-3, 3e-3):
            t0 = time.time(); D, O, L = s.sample(20000, pL, 10, seed=1)
            dt = time.time() - t0; fail = (m.decode_batch(D)[:, 0] != O[:, 0]).mean()
            print(f"d={d} pL={pL:g}: det frac {D.mean():.4f} leaked {L.mean():.4f} MWPM P_fail {fail:.4f} ({dt:.1f}s)")
        # sanity: with pL = 0 the frame simulator must match stim's own sampler
    c = memory_circuit(3, 10, 5e-3); D, O, _ = LeakySampler(c).sample(200000, 0, seed=2)
    D2, O2 = c.compile_detector_sampler(seed=3).sample(200000, separate_observables=True)
    print("pL=0 check: det frac", D.mean().round(5), "vs stim", D2.mean().round(5), "| obs", O.mean().round(5), O2.mean().round(5))
