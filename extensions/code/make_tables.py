"""make_tables.py: markdown tables for paper/paper.md from the result files (prints to stdout)."""
import json, sys
from common import REPO
R = f"{REPO}/extensions/results"


def lab(run):
    return run.replace("_alpha", ", α = ").replace("T", "T = ", 1).replace("_pL", ", p_L = ")


def hardware(name="test_main", ours="stream_s1+vote_v1"):
    B = json.load(open(f"{R}/{name}.json")); cols = ["mwpm", "gnn", "vote_v1", "stream_s1", ours]
    print("| run | shots | MWPM | GNN-RNN | vote network | StreamNet | ensemble | ensemble against GNN-RNN |\n|---|---|---|---|---|---|---|---|")
    for r in B["rows"]:
        v = B["vs_gnn_per_run"][ours][r["run"]]
        print(f"| {lab(r['run'])} | {r['shots']} | " + " | ".join(f"{r[c]['pfail']:.4f}" for c in cols)
              + f" | {v['rel'] * 100:+.1f} % [{v['rel_lo'] * 100:+.1f}, {v['rel_hi'] * 100:+.1f}] |")
    print(f"| failures | {sum(r['shots'] for r in B['rows'])} | " + " | ".join(str(sum(r[c]["fails"] for r in B["rows"])) for c in cols) + " | |")


def sim():
    B = json.load(open(f"{R}/sim_test.json")); L = {r["run"]: r for r in json.load(open(f"{R}/sim_test_leak.json"))["rows"]}
    print("| p_L | decoder | T = 5 | T = 10 | T = 20 | T = 50 | T = 100 | failures |\n|---|---|---|---|---|---|---|---|")
    for pl in ["0", "0.0005", "0.002", "0.005"]:
        for c, n in [("mwpm", "MWPM"), ("tracker", "HMM tracker + MWPM"), ("stream_sim", "StreamNet"), ("oracle", "oracle + MWPM")]:
            if c == "tracker" and pl == "0": continue
            rows = [(L if c == "tracker" else {r["run"]: r for r in B["rows"]})[f"T{T}_pL{pl}"] for T in (5, 10, 20, 50, 100)]
            print(f"| {pl} | {n} | " + " | ".join(f"{r[c]['pfail']:.4f}" for r in rows) + f" | {sum(r[c]['fails'] for r in rows)} |")


{"hardware": hardware, "sim": sim}[sys.argv[1]](*sys.argv[2:])
