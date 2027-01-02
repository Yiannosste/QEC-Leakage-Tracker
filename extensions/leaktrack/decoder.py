"""The decoder for a Stim circuit of your own. It learns the noise from the detection events alone, no labels.

    d = Decoder(circuit)                         a memory experiment, detectors with coordinates (x, y, t), one TICK per step
    d.learn(detections)                          detections: shots x detectors, 0 or 1
    flips = d.decode(detections)                 the logical flip of every shot
    flips = d.decode(detections, online=True)    sees at most 3 rounds ahead
    d.leaky()                                    how much of the time each qubit is leaked, the worst first

    python decoder.py                            a test on simulated shots whose noise is known
"""
import copy, numpy as np
from lt3 import LT3
from lt5 import LT5
from lt11 import as11
EDGE = 2        # errors in the first and last two layers have rates of their own, all other rounds share theirs

class Decoder:
    def __init__(s, circuit, leak=1e-3, back=0.1):
        """The rates in the circuit are only a first guess. leak, back: first guess of the chance per round that a qubit leaks, and that it comes back"""
        m = LT3.from_circuit(circuit, pL=leak, tau=1 / back).prep(); m.__class__ = LT5; s.m = as11(m.prep5())
        c = circuit.get_detector_coordinates(); x = np.array([c[i][:3] for i in range(m.nd)])[m.key]; last = x[:, 2].max(); number = {}
        def name(D, logical):
            t = x[D[0], 2]; when = ('start', t) if t < EDGE else ('end', last - t) if last - t < EDGE else 'middle'
            return when, logical, tuple(map(tuple, x[D] - [0, 0, t]))
        s.cls = np.array([number.setdefault(name(D, o), len(number)) for D, o, _ in m.mech]); s.size = np.bincount(s.cls)
        s.guess = np.bincount(s.cls, m.mp) / s.size; s.p = s.guess.copy()                     # one rate per class of errors
        s.can = m.pB[:, 0] > 0; s.b = np.where(s.can, leak, 0.); s.d = np.full(m.nq, back)    # leak and return rate per qubit

    def rates(s):
        wide = lambda v: np.repeat(v[:, None], s.m.R, 1)
        return dict(mp=s.p[s.cls], pB=np.where(s.m.pB > 0, wide(s.b), 0), pD=wide(s.d))

    def learn(s, detections, steps=30, batch=1000, seed=0, log=None):
        """EM: ask the decoder how often each error probably happened, take that as the new rate, repeat. Returns the mean log P(shot) of every step"""
        rng = np.random.default_rng(seed); S = None; history = []; on = s.m.pB > 0
        for it in range(steps):
            D = detections[rng.choice(len(detections), min(batch, len(detections)), replace=False)]
            _, e, c, leaked = s.m.run(D, K=1000, dcut=1e-3, delta=1e-4, flo=1e-3, learn=True, occ=True, **s.rates()); ok = e > -1e299; n = ok.sum(); L = leaked[ok].sum(0).astype(float)
            A = [np.bincount(s.cls, c['err'].sum(1)), n * s.size.astype(float),                                                # errors, chances for an error
                 (c['birth'] * on).sum(1), n * on[:, 0] + ((n - L[:, :-1]) * on[:, 1:]).sum(1),                                 # new leaks, chances to leak
                 c['back'][:, 1:].sum(1), (c['back'] + c['stay'])[:, 1:].sum(1)]                                               # returns, chances to return
            g = (it + 1) ** -0.6; S = A if S is None else [(1 - g) * a + g * b for a, b in zip(S, A)]; w = 4                   # a running mean over the batches
            s.p = np.clip((w * S[0] + 5 * s.guess) / (w * S[1] + 5), 1e-6, .45)
            s.b = np.where(s.can, np.clip((w * S[2] + 1) / (w * S[3] + 1000), 1e-6, .1), 0); s.d = np.clip((w * S[4] + 2) / (w * S[5] + 40), 1e-3, .9)
            history.append(float(e[ok].mean()))
            if log: log(f'step {it + 1}: mean log P(shot) {history[-1]:.3f}')
        return history

    def log_odds(s, detections, online=False, track=True):
        """log P(flip) / P(no flip) for every shot. track=False: the same sum without leaked qubits"""
        run = lambda D, cut, **k: s.m.run(D, K=1000, dcut=cut, delta=cut / 10, flo=1e-3, blind=not track, **k, **s.rates())[0]; out = np.empty(len(detections))
        for i in range(0, len(out), 1000):
            D = detections[i:i + 1000]
            if online: out[i:i + 1000] = run(D, 1e-4, la=1, lag=1); continue
            l = run(D, 1e-3); unsure = np.abs(l) < 3                                         # a quick search first, a finer one for the unsure shots
            if unsure.any(): l[unsure] = run(D[unsure], 1e-4)
            out[i:i + 1000] = l
        return out

    def decode(s, detections, **k): return s.log_odds(detections, **k) > 0
    def leaky(s): return sorted(((int(q), float(s.b[q] / (s.b[q] + s.d[q]))) for q in np.nonzero(s.can)[0]), key=lambda x: -x[1])

if __name__ == '__main__':
    import time, pymatching
    from leaky_sampler import LeakySampler, memory_circuit
    d, rounds, stay, n = 5, 15, 8., 6000; real = memory_circuit(d, rounds, 2.5e-3); sim = LeakySampler(real); rng = np.random.default_rng(5)
    qubits = np.nonzero(sim.leakable)[0]; bad = rng.choice(qubits, 3, replace=False); leak = np.zeros(sim.nq); leak[qubits] = 3e-4; leak[bad] = [2e-2, 1e-2, 5e-3]       # three qubits leak a lot
    sim.leakable = leak; train, _, _ = sim.sample(n, 1., stay, seed=1); D, O, _ = sim.sample(n, 1., stay, seed=2); O = O.ravel().astype(bool)
    fails = lambda x: int((x != O).sum()); t = time.time()
    a = Decoder(memory_circuit(d, rounds, 1e-3)); before = fails(a.decode(D)); a.learn(train); t = time.time() - t                                                       # starts with wrong rates
    b = Decoder(real, back=1 / stay); b.b = leak.copy()                                                                                                              # knows the true noise
    match = pymatching.Matching.from_detector_error_model(real.detector_error_model(decompose_errors=True)).decode_batch(D)[:, 0].astype(bool)
    print(f'{n} shots, d = {d}, {rounds} rounds. Failures:'); f = lambda name, v: print(f'    {name:52s}{v:5d}')
    f('matching, knows the true errors but not the leakage', fails(match)); f('mine, starts with wrong rates', before); f(f'mine, after learning from {n} other shots, no labels', fails(a.decode(D)))
    f('    the same without leak tracking', fails(a.decode(D, track=False))); f('    the same online, 3 rounds ahead', fails(a.decode(D, online=True))); f('mine, told the true noise', fails(b.decode(D)))
    print('    true leaky qubits', {int(q): round(float(leak[q] / (leak[q] + 1 / stay)), 3) for q in bad}, '| found', {q: round(v, 3) for q, v in a.leaky()[:4]}, f'| learning took {t:.0f} s')
