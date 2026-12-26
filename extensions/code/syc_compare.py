"""Test-set comparison for Sycamore: LER per round (syc_io.ler, weighted, rmin=3) per center/basis/fold for our two
variants and for Google's shipped decoders on the same test shots, and pooled exact McNemar against each Google decoder.
usage: syc_compare.py d   -> <SYC_OUT>/compare_d<d>.json
"""
import os, sys, json
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import syc_io

D = int(sys.argv[1]); OUT = os.environ["SYC_OUT"]
ex = {k: v for k, v in syc_io.experiments().items() if k[1] == D}
rows, pool, lers = [], {}, {}
for (b, d, c), runs in sorted(ex.items()):
    rs = sorted(runs)
    for f in ("even", "odd"):
        goog_w = {}; ours_w = {}
        for v in ("static", "net"):
            fn = f"{OUT}/b{b}_d{D}_{c}_{f}_{v}_s0_test_wrong.npz"
            if os.path.exists(fn): ours_w[v] = np.load(fn)
        for r in rs:
            _, y, _, _ = syc_io.load(runs, D, r); te = syc_io.split(len(y), f)[2]
            for k, p in syc_io.google_predictions(runs[r]).items(): goog_w.setdefault(k, {})[r] = p[te] != y[te]
            shots = len(te)
        row = dict(basis=b, center=c, fold=f, shots_per_round=shots)
        for name, wd in [(v, {r: w[f"r{r}"] for r in rs}) for v, w in ours_w.items()] + list(goog_w.items()):
            e = [int(wd[r].sum()) for r in rs]
            row[name] = dict(errors=e, ler=float(syc_io.ler(e, [shots] * len(rs), rs, 3)))
            lers.setdefault(name, []).append(row[name]["ler"])
        for v in ours_w:
            for g in goog_w:
                a = pool.setdefault(f"{v}_vs_{g}", [0, 0, 0, 0])       # ours errors, google errors, only ours wrong, only google wrong
                for r in rs:
                    o, q = ours_w[v][f"r{r}"], goog_w[g][r]
                    a[0] += int(o.sum()); a[1] += int(q.sum()); a[2] += int((o & ~q).sum()); a[3] += int((q & ~o).sum())
        rows.append(row)
mc = {k: dict(ours=a[0], google=a[1], only_ours_wrong=a[2], only_google_wrong=a[3],
              p=float(binomtest(a[2], a[2] + a[3], 0.5).pvalue) if a[2] + a[3] else 1.0) for k, a in pool.items()}
mean = {k: dict(mean_ler_pct=100 * float(np.mean(v)), n=len(v)) for k, v in lers.items()}
json.dump(dict(rows=rows, mean_ler=mean, mcnemar_pooled=mc), open(f"{OUT}/compare_d{D}.json", "w"), indent=1)
for r in rows:
    print(r["basis"], r["center"], r["fold"], {k: f"{100 * r[k]['ler']:.3f}" for k in r if isinstance(r[k], dict)})
print("mean LER %", {k: f"{v['mean_ler_pct']:.3f} (n={v['n']})" for k, v in mean.items()})
for k, v in mc.items(): print(k, v)
