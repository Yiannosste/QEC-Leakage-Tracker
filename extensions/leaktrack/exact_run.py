from exact import *
S=LeakySampler(memory_circuit(3,3,4e-3)); q=S.data_q+S.measure_q; rng=np.random.default_rng(7)
main(3,60,[sorted(int(x) for x in rng.choice(q,3,replace=False)) for _ in range(4)])
main(4,60,[sorted(int(x) for x in rng.choice(q,2,replace=False)) for _ in range(6)])
