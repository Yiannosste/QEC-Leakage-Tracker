"""compare_memory.py: one table for every decoder on the simulated memory test sets with leakage.

Reads results/leak_test_lf1.json (MWPM, LeakFlag + MWPM, oracle + MWPM), work/lbm_test_lf1.json or
results/lbm_test_lf1.json (LeakFlag + BM, oracle + BM) and results/offline_memory_leak.json (correlated matching,
belief-matching, BP-OSD, exact ML from the baseline benchmark). Paired exact McNemar tests of LeakFlag + BM against
the best leakage-blind decoder of each set use the per-shot fail indices.
usage: python compare_memory.py [--out ../results/memory_leak_table.md]
"""
import os, json, argparse
import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); WORK = os.path.join(HERE, "..", "work")
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(RES, "memory_leak_table.md")); a = ap.parse_args()


def load(name):
    for d in (RES, WORK):
        p = os.path.join(d, name)
        if os.path.exists(p): return json.load(open(p))
    return {}


lf, lbm, off = load("leak_test_lf1.json"), load("lbm_test_lf1.json"), load("offline_memory_leak.json")
BLIND = ["mwpm", "corr", "bm", "bposd", "ml"]
NAMES = dict(mwpm="MWPM", corr="corr. matching", bm="belief-matching", bposd="BP-OSD", ml="exact ML",
             lflag="LeakFlag+MWPM", lbm="LeakFlag+BM", oracle_bm="oracle+BM")
rows = ["| d | T | p_L | " + " | ".join(NAMES[k] for k in BLIND + ["lflag", "lbm", "oracle_bm"]) + " | LeakFlag+BM vs best blind | p |",
        "|" + "---|" * (len(BLIND) + 7)]
for key in sorted(lf, key=lambda k: (lf[k]["d"], lf[k]["T"], lf[k]["pL"])):
    v = lf[key]; n = v["shots"]; o = off.get(key, {}); b = lbm.get(key, {})
    fails = {k: o[k]["fails"] for k in BLIND if isinstance(o.get(k), dict) and "fails" in o[k]}
    fails.setdefault("mwpm", v["mwpm"]["fails"]); fails["lflag"] = v["lflag"]["fails"]
    for k in ("lbm", "oracle_bm"):
        if k in b: fails[k] = b[k]["fails"]
    cells = [f"{fails[k] / n:.4f}" if k in fails else "" for k in BLIND + ["lflag", "lbm", "oracle_bm"]]
    rel = pv = ""
    blind = {k: fails[k] for k in BLIND if k in fails}
    if "lbm" in fails and blind:
        best = min(blind, key=blind.get); rel = f"{100 * (fails['lbm'] / blind[best] - 1):+.0f} % vs {NAMES[best]}"
        if best in o and "fail_idx" in o[best]:
            A, B = set(b["lbm"]["fail_idx"]), set(o[best]["fail_idx"])
            only_lbm_right, only_best_right = len(B - A), len(A - B)
            pv = f"{binomtest(only_lbm_right, only_lbm_right + only_best_right, 0.5).pvalue:.1e}" if only_lbm_right + only_best_right else "1"
    rows.append(f"| {v['d']} | {v['T']} | {v['pL']:g} | " + " | ".join(cells) + f" | {rel} | {pv} |")
open(a.out, "w").write("Failure rate per shot, 20 000 shots per set. Empty cell: not run.\n\n" + "\n".join(rows) + "\n")
print("\n".join(rows))
