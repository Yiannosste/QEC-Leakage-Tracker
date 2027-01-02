"""The decoder in plain Python. It is slow. It is here to be read, and to check the fast engine (lt11.cpp).

    python simple.py        decodes simulated shots with leakage at d = 3, with this file and with the fast engine

A story says which errors happened and which qubits were leaked in which rounds. The decoder sweeps through the
detectors in time order and keeps a table {state: probability}. A state is all that the future needs to know:

    (parity of the open detectors and of the logical bit,  leaked qubits)

Two stories in the same state have the same future, so they merge and their probabilities add.
"""
import time, itertools, numpy as np
from math import log

def echelon(kicks):
    """The random kicks of one leaked qubit in one round, as bit masks -> basis kicks {first detector: mask}.
    Every basis kick starts at another detector, so the measured value of that detector decides if it happened."""
    basis = {}
    for v in kicks:
        while v:
            first = (v & -v).bit_length() - 1
            if first not in basis: basis[first] = v; break
            v ^= basis[first]
    return basis

def prepare(m):
    """m: nd detectors in time order, errors m.mech = [(detectors, logical, p)], kicks m.grp = {(qubit, round): masks}.
    Bit i of a mask is detector i, bit nd is the logical bit."""
    nd = m.nd; error, kick, decide, forget = ([[] for _ in range(nd)] for _ in range(4)); start, end = {}, {}
    for dets, logical, p in m.mech: error[dets[0]].append((sum(1 << i for i in dets) | logical << nd, p))
    for qr, masks in m.grp.items():
        b = echelon(masks); b.pop(nd, None)          # a kick on the logical bit alone tells nothing
        if b: start[qr], end[qr] = min(b), max(b)
        for first, v in b.items(): kick[first].append((qr, v))
    for q in {q for q, r in start}:                  # at which detector is it decided that q is leaked in round r?
        t, when = nd, {}
        for r in range(max(r for x, r in start if x == q), -1, -1): t = min(t, start.get((q, r), t)); when[r] = t
        for r, t in when.items(): decide[t].append((r, q)); forget[max(end.get((q, r), 0), when.get(r + 1, 0))].append((q, r))
    return error, kick, [sorted(x) for x in decide], forget

def decode(m, steps, leak, back, shot, K=300, cut=1e-4, price=0.3):
    """shot: 0/1 per detector in time order. leak[q], back[q]: chance per round that q leaks, and that it comes back.
    Returns log P(logical = 1) / P(logical = 0) given the shot, and log P(shot)."""
    error, kick, decide, forget = steps; seen = sum(int(v) << i for i, v in enumerate(shot)); detectors = (1 << m.nd) - 1
    def hope(s): return s[1] * price ** ((s[0][0] ^ seen) & detectors).bit_count()   # every unexplained detection still costs something.
    def best(table):                                                                  # hope only decides what to drop. The sum uses the true w
        if len(table) <= K: return table
        return dict(sorted(table.items(), key=hope, reverse=True)[:K])
    def branch(states, options):
        """options(state) gives the pairs (new state, factor). Equal states merge"""
        new = {}; floor = cut * max(map(hope, states.items()))
        for s, w in states.items():
            for t, f in options(s):
                if hope((t, w * f)) > floor: new[t] = new.get(t, 0.0) + w * f
        return best(new)
    states = {(0, frozenset()): 1.0}; evidence = 0.0
    for i in range(m.nd):
        for r, q in decide[i]:                       # is qubit q leaked in round r?
            def options(s): p = 1 - back[q] if (q, r - 1) in s[1] else leak[q]; return (s, 1 - p), ((s[0], s[1] | {(q, r)}), p)
            states = branch(states, options)
        for mask, p in error[i]:                     # did this error happen?
            states = branch(states, lambda s: ((s, 1 - p), ((s[0] ^ mask, s[1]), p)))
        def options(s):                              # random kicks of the leaked qubits, each with chance 1/2
            mine = [v for qr, v in kick[i] if qr in s[1]]; out = []; left = s[1].difference(forget[i])
            for guess in itertools.product((0, 1), repeat=max(len(mine) - 1, 0)):
                x = s[0]
                for g, v in zip(guess, mine): x ^= g * v
                if (x ^ seen) >> i & 1:              # detector i has the wrong value, and nothing later can change it
                    if not mine: continue            # no kick explains it, so the story is impossible
                    x ^= mine[-1]                    # the last kick must have happened: no guess and no extra story
                out.append(((x, left), 0.5 ** len(mine)))
            return out
        states = branch(states, options)
        total = sum(states.values()); evidence += log(total); done = seen & 1 << i; seen ^= done
        states = {(x ^ done, leaked): w / total for (x, leaked), w in states.items()}
    one = sum(w for (x, _), w in states.items() if x >> m.nd & 1); zero = sum(states.values()) - one
    return log(max(one, 1e-300)) - log(max(zero, 1e-300)), evidence

if __name__ == '__main__':
    import pymatching
    from lt3 import LT3
    from lt5 import LT5
    from lt11 import as11
    from leaky_sampler import LeakySampler, memory_circuit
    d, rounds, noise, leak, stay = 3, 4, 4e-3, 0.02, 6.0           # a leaked qubit stays leaked for 6 rounds on average
    c = memory_circuit(d, rounds, noise); sampler = LeakySampler(c)
    def model(leakable, leak): m = LT3.from_circuit(c, pL=leak, tau=stay, leakable=leakable).prep(); m.__class__ = LT5; m.prep5(); return m
    # 1. the same numbers as the fast engine. Three qubits may leak, so that both can keep every story that matters
    sampler.leakable = np.isin(np.arange(sampler.nq), [sampler.data_q[4], sampler.data_q[1], sampler.measure_q[3]])
    D, _, _ = sampler.sample(20000, leak, stay, seed=1); D = D[np.argsort(-D.sum(1), kind='stable')[:4000:200]]
    m = model(sampler.leakable, leak); steps = prepare(m); q = np.zeros(m.nq); l, e = as11(m).run(D, K=30000, dcut=1e-10, delta=1e-11)[:2]
    print(f'{len(D)} shots with many detections, d = {d}, {rounds} rounds, three qubits may leak. Difference to the fast engine in the log-odds:')
    for K, cut in ((300, 1e-6), (1000, 1e-8), (3000, 1e-10)):      # both drop unlikely stories, but not the same ones. The wider the search, the closer they are
        t = time.time(); r = np.array([decode(m, steps, q + leak, q + 1 / stay, s, K, cut) for s in D[:, m.key].astype(int)]); gap = np.abs(r[:, 0] - l)
        print(f'    at most {K} states: median {np.median(gap):.4f}, largest {gap.max():.3f}, {(time.time() - t) / len(D):.1f} s per shot', flush=True)
    # 2. what it is good for. Every qubit may leak
    d, rounds, noise, leak = 5, 20, 2e-3, 2e-3; c = memory_circuit(d, rounds, noise); sampler = LeakySampler(c); D, O, _ = sampler.sample(5000, leak, stay, seed=2); O = O.ravel()
    fast = as11(model(sampler.leakable, leak)); wrong = lambda **k: int(((fast.run(D, K=1000, dcut=1e-3, delta=1e-4, la=1, **k)[0] > 0) != O).sum()); t = time.time(); tracking = wrong(); t = time.time() - t
    match = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True)).decode_batch(D)[:, 0]
    print(f'{len(D)} shots, d = {d}, {rounds} rounds, every qubit may leak. Failures: matching {(match != O).sum()}, my decoder without leak tracking {wrong(blind=True)}, with leak tracking {tracking} ({1e6 * t / len(D) / rounds:.0f} us per round)')
