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
lbmg = load("lbm_test_lf1g.json")   # gated: flags used only when one exceeds 0.5
BLIND = ["mwpm", "corr", "bm", "bposd", "ml"]
NAMES = dict(mwpm="MWPM", corr="corr. matching", bm="belief-matching", bposd="BP-OSD", ml="exact ML",
             lflag="LeakFlag+MWPM", lbm="LeakFlag+BM", lbmg="LeakFlag+BM gated", oracle_bm="oracle+BM")
OURS = ["lflag", "lbm", "lbmg", "oracle_bm"]
rows = ["| d | T | p_L | " + " | ".join(NAMES[k] for k in BLIND + OURS) + " | LeakFlag+BM vs best blind | p | gated vs best blind | p |",
        "|" + "---|" * (len(BLIND) + len(OURS) + 7)]
for key in sorted(lf, key=lambda k: (lf[k]["d"], lf[k]["T"], lf[k]["pL"])):
    v = lf[key]; n = v["shots"]; o = off.get(key, {}); b = lbm.get(key, {})
    fails = {k: o[k]["fails"] for k in BLIND if isinstance(o.get(k), dict) and "fails" in o[k]}
    fails.setdefault("mwpm", v["mwpm"]["fails"]); fails["lflag"] = v["lflag"]["fails"]
    for k in ("lbm", "oracle_bm"):
        if k in b: fails[k] = b[k]["fails"]
    bg = lbmg.get(key, {})
    if "lbm" in bg: fails["lbmg"] = bg["lbm"]["fails"]
    cells = [f"{fails[k] / n:.4f}" if k in fails else "" for k in BLIND + OURS]
    blind = {k: fails[k] for k in BLIND if k in fails}
    tail = ""
    for ours, src in (("lbm", b), ("lbmg", bg)):
        rel = pv = ""
        if ours in fails and blind:
            best = min(blind, key=blind.get); rel = f"{100 * (fails[ours] / blind[best] - 1):+.0f} % vs {NAMES[best]}"
            if best in o and "fail_idx" in o[best]:
                A, B = set(src["lbm"]["fail_idx"]), set(o[best]["fail_idx"])
                x, y = len(B - A), len(A - B)
                pv = f"{binomtest(x, x + y, 0.5).pvalue:.1e}" if x + y else "1"
        tail += f" | {rel} | {pv}"
    rows.append(f"| {v['d']} | {v['T']} | {v['pL']:g} | " + " | ".join(cells) + tail + " |")
open(a.out, "w").write("Failure rate per shot, 20 000 shots per set. Empty cell: not run.\n\n" + "\n".join(rows) + "\n")
print("\n".join(rows))
