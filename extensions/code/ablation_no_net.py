"""ablation_no_net.py: my decoder with and without PriorNet (train_uml.py --no_net --tag nonet), memory d = 3 test.

Without the network the noise model is trained on the labels but is the same for every shot. Both models were chosen on
val. The full model is seed 0 (tag u1). Paired by shot, exact McNemar. Output: ../results/ablation_no_net.json
"""
import json, os
import numpy as np
from scipy.stats import binomtest
from common import OUT, load_run, part_indices
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
full = np.load(f"{RES}/uml_memory_d3_u1_test_wrong.npz"); gnn = json.load(open(f"{RES}/paired_gnnrnn_memory.json"))
bm = {(r["patch"], r["T"]): r["bm"] for r in json.load(open(f"{RES}/offline_memory.json"))["rows"]}
out = []
for p in ["memory_d3_q85", "memory_d3_q36"]:
    tot = np.zeros(6, int)
    for t in [5, 10, 20, 30, 50]:
        dets, obs, _ = load_run(f"T{t}", p); te = part_indices(dets, "test")
        s = (np.load(f"{OUT}/{p}/T{t}/uml_nonet_logit.npy")[te] > 0) != obs[te].astype(bool)
        f = np.unpackbits(full[f"{p}_T{t}"])[:len(te)].astype(bool)
        r = np.array([bm[p, t], gnn[p][f"T{t}_u1"]["gnnrnn"], s.sum(), f.sum(), (s & ~f).sum(), (~s & f).sum()]); tot += r
        out.append(dict(patch=p, T=t, **{k: int(v) for k, v in zip(["bm", "gnnrnn", "no_net", "full", "only_no_net_wrong", "only_full_wrong"], r)}))
        print(p, t, r)
    pv = float(binomtest(int(tot[5]), int(tot[4] + tot[5])).pvalue)
    out.append(dict(patch=p, T="all", bm=int(tot[0]), gnnrnn=int(tot[1]), no_net=int(tot[2]), full=int(tot[3]), only_no_net_wrong=int(tot[4]), only_full_wrong=int(tot[5]), p=pv))
    print(p, "all", tot, "p", pv)
json.dump(out, open(f"{RES}/ablation_no_net.json", "w"), indent=1)
