"""bench_latency.py: wall-clock decoding time per shot on one CPU core.

Decoders: MWPM, belief-matching (BM), LeakFlag forward pass alone, LeakFlag + MWPM, LeakFlag + BM (gated).
Shots come from the leaky sampler (p = 3e-3, p_L = 2e-3, tau = 10), so the syndromes look like the test sets.
Everything runs with one thread and one shot at a time (batch 1), which is the honest number for a real-time
decoder. LeakFlag is also timed in batches of 256 to show the throughput a GPU or FPGA would start from.
usage: python bench_latency.py [--n 300] [--d 3 5 7] [--T 10 20 50]
"""
import os, json, time, argparse
import numpy as np, torch
from common import OUT
from gennet import CodeGraph
from leakflag import QubitGraph, load
from leak_bm import LeakBM
from leak_matching import QubitEdgeMap, ReweightMatcher
from leaky_sampler import LeakySampler, memory_circuit

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--ckpt", default="../models/lf1.pt")
ap.add_argument("--d", type=int, nargs="+", default=[3, 5, 7]); ap.add_argument("--T", type=int, nargs="+", default=[10, 20, 50])
ap.add_argument("--out", default="latency.json"); a = ap.parse_args()
torch.set_num_threads(1); net, _ = load(a.ckpt); net.eval()
cfg = json.load(open(f"{OUT}/lbm_cfg_lf1g.json")) if os.path.exists(f"{OUT}/lbm_cfg_lf1g.json") else dict(rho=0.15, thresh=0.05, gate=0.5)


def per_shot(fn, n):
    ts = []
    for s in range(n):
        t0 = time.perf_counter(); fn(s); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return dict(median_ms=float(np.median(ts)), p99_ms=float(np.percentile(ts, 99)), mean_ms=float(ts.mean()))


res = {}
for d in a.d:
    for T in a.T:
        c = memory_circuit(d, T, 3e-3); D, O, _ = LeakySampler(c).sample(a.n, 2e-3, 10.0, seed=9 * 10**6 + 100 * d + T)
        g = CodeGraph(c.detector_error_model()); qg = QubitGraph(c, g); gt = g.tensors(); R = g.T1 - 1
        B, ism = torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure); qs = np.array(qg.qubits)
        qm = QubitEdgeMap(c); rm = ReweightMatcher(qm); bm = LeakBM(c)
        PI = np.zeros((a.n, len(qs), R), np.float32)

        def flags(s):
            with torch.no_grad():
                PI[s] = torch.sigmoid(net(torch.from_numpy(g.featurize(D[s:s + 1])), gt, B, ism, R)).numpy()[0]

        r = dict(d=d, T=T, shots=a.n)
        r["mwpm"] = per_shot(lambda s: qm.m.decode(D[s]), a.n)
        r["bm"] = per_shot(lambda s: bm.decode_flags(D[s:s + 1]), min(a.n, 100))
        r["leakflag_net"] = per_shot(flags, a.n)                     # also fills PI for the two combined decoders
        r["leakflag_mwpm_match"] = per_shot(lambda s: rm.decode(D[s:s + 1], PI[s:s + 1], qs, cfg["rho"], cfg["thresh"]), a.n)
        r["leakflag_bm_match"] = per_shot(lambda s: bm.decode_flags(D[s:s + 1], PI[s:s + 1], qs, cfg["rho"], cfg["thresh"], cfg["gate"]), min(a.n, 100))
        with torch.no_grad():
            Db = torch.from_numpy(g.featurize(np.repeat(D[:1], 256, 0))); t0 = time.perf_counter()
            net(Db, gt, B, ism, R); r["leakflag_net_batch256_ms_per_shot"] = (time.perf_counter() - t0) * 1e3 / 256
        for k in ("leakflag_mwpm", "leakflag_bm"):
            r[k + "_total_median_ms"] = r["leakflag_net"]["median_ms"] + r[k + "_match"]["median_ms"]
        res[f"d{d}_T{T}"] = r
        print(f"d{d} T{T}: MWPM {r["mwpm"]["median_ms"]*1e3:.0f} us, BM {r['bm']['median_ms']:.1f} ms, LeakFlag net {r['leakflag_net']['median_ms']:.1f} ms "
              f"(batched {r['leakflag_net_batch256_ms_per_shot']:.2f}), LF+MWPM {r['leakflag_mwpm_total_median_ms']:.1f} ms, LF+BM {r['leakflag_bm_total_median_ms']:.1f} ms", flush=True)
        json.dump(res, open(f"{OUT}/{a.out}", "w"), indent=1)
