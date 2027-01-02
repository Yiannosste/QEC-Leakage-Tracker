"""offline_memory_table.py: collect offline_memory.py and compare with my decoder (seed 0) on the same test shots.

d = 3: paired, exact McNemar on all T together. d = 5: counts only (my per-shot predictions are not in the repo).
Output: ../results/offline_memory.json and the markdown table of notes/10_literature.md.
"""
import json, os
import numpy as np
from scipy.stats import binomtest
from common import OUT
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
T, D = [5, 10, 20, 30, 50], ["mwpm", "corr", "bm", "ml"]
z = np.load(f"{RES}/uml_memory_d3_u1_test_wrong.npz")
d5 = {r["run"]: r for r in json.load(open(f"{RES}/uml_memory_d5_test.json"))}
gnn = json.load(open(f"{RES}/paired_gnnrnn_memory.json"))
out = {"rows": [], "pooled": {}}
print("| patch | T | MWPM | corr. matching | belief-matching | exact ML | GNN-RNN | UML |\n|---|---|---|---|---|---|---|---|")
for p, tag in [("memory_d3_q85", "u1"), ("memory_d3_q36", "u1"), ("memory_d5_q85", "z1")]:
    tot, only = {k: 0 for k in D + ["gnnrnn", "uml"]}, {k: [0, 0] for k in D}
    for t in T:
        c = json.load(open(f"{OUT}/offline_mem_{p}_T{t}.json")); r = {k: c[k] for k in D}
        r["gnnrnn"] = gnn[p][f"T{t}_{tag}"]["gnnrnn"]
        if "d3" in p:
            w = np.load(f"{OUT}/{p}/T{t}/offline_test_wrong.npz")
            m = np.unpackbits(z[f"{p}_T{t}"])[:len(w["te"])].astype(bool)
            r["uml"] = int(m.sum()); assert r["uml"] == gnn[p][f"T{t}_{tag}"]["mine"]
            for k in D:
                only[k][0] += int((w[k] & ~m).sum()); only[k][1] += int((~w[k] & m).sum())
        else:
            r["uml"] = d5[f"T{t}"]["uml_test"]
        for k in tot: tot[k] += r[k]
        out["rows"].append(dict(patch=p, T=t, shots=c["shots"], **r))
        print(f"| {p[7:].replace('_', ' ')} | {t} | " + " | ".join(str(r[k]) for k in D + ["gnnrnn"]) + f" | **{r['uml']}** |")
    print(f"| {p[7:].replace('_', ' ')} | all | " + " | ".join(str(tot[k]) for k in D + ["gnnrnn"]) + f" | **{tot['uml']}** |")
    pv = {k: float(binomtest(b, a + b).pvalue) for k, (a, b) in only.items()} if "d3" in p else None
    out["pooled"][p] = dict(errors=tot, reduction_pct={k: round(100 * (1 - tot["uml"] / tot[k]), 1) for k in D}, mcnemar_p=pv)
json.dump(out, open(f"{RES}/offline_memory.json", "w"), indent=1)
print(json.dumps(out["pooled"], indent=1))
