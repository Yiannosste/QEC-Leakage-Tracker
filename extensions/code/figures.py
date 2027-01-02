"""figures.py: the figures of extensions/paper from the benchmark JSON files.
usage: python figures.py --bench test_main --ours stream_s1 [--second vote_v1]
Output: extensions/paper/fig_main.png (failure rate per run) and fig_gain.png (change against the GNN-RNN).
"""
import json, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import REPO

ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="test_main"); ap.add_argument("--ours", required=True)
ap.add_argument("--second", default=None); ap.add_argument("--ours_label", default="StreamNet (this work)")
ap.add_argument("--second_label", default="vote network (this work)"); ap.add_argument("--suffix", default="")
a = ap.parse_args()
B = json.load(open(f"{REPO}/extensions/results/{a.bench}.json")); R = {r["run"]: r for r in B["rows"]}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
SER = [("mwpm", "MWPM", "#8a8a8a", "s"), ("gnn", "GNN-RNN (Lange et al.)", "#f47230", "D")]
if a.second: SER.append((a.second, a.second_label, "#6a4ce2", "^"))
SER.append((a.ours, a.ours_label, "#257de0", "o"))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
panels = [("native readout", ["T5", "T10", "T20", "T50", "T100"], [5, 10, 20, 50, 100], "rounds T", True),
          ("T = 20, rotated readout", ["T20"] + [f"T20_alpha{x}" for x in ("0.15", "0.3", "0.45", "0.6", "0.8", "1.0")], [0, .15, .3, .45, .6, .8, 1.0], "rotation angle α (rad)", False),
          ("T = 100, rotated readout", ["T100"] + [f"T100_alpha{x}" for x in ("0.15", "0.3", "0.45", "0.6", "0.8", "1.0")], [0, .15, .3, .45, .6, .8, 1.0], "rotation angle α (rad)", False)]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), dpi=200)
for ax, (title, runs, xs, xl, logx) in zip(axes, panels):
    for key, lab, col, mk in SER:
        p = np.array([R[r][key]["pfail"] for r in runs]); lo = np.array([R[r][key]["lo"] for r in runs]); hi = np.array([R[r][key]["hi"] for r in runs])
        ax.errorbar(xs, p, yerr=[p - lo, hi - p], color=col, marker=mk, ms=4.5, lw=1.6, capsize=2, elinewidth=1, label=lab,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3 if key == a.ours else 2)
    ax.set_yscale("log"); ax.set_title(title, fontsize=9, color=INK, loc="left"); ax.set_xlabel(xl)
    if logx: ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].set_ylabel("logical failure rate"); axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{REPO}/extensions/paper/fig_main{a.suffix}.png"); plt.close(fig)

# change of the failure rate against the GNN-RNN, paired bootstrap interval, one row per run
V = B["vs_gnn_per_run"][a.ours]; runs = list(V); y = np.arange(len(runs))[::-1]
fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
rel = np.array([V[r]["rel"] for r in runs]) * 100; lo = np.array([V[r]["rel_lo"] for r in runs]) * 100; hi = np.array([V[r]["rel_hi"] for r in runs]) * 100
ax.axvline(0, color=MUTED, lw=1)
ax.errorbar(rel, y, xerr=[rel - lo, hi - rel], fmt="o", color="#257de0", ms=5, capsize=2, elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.6)
ax.set_yticks(y); ax.set_yticklabels([r.replace("_alpha", ", α = ").replace("T", "T = ", 1) for r in runs], color=INK)
ax.set_xlabel("change of the failure rate against the GNN-RNN (%)"); ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title(f"{B['part']} split, same shots, 95 % paired bootstrap interval", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig(f"{REPO}/extensions/paper/fig_gain{a.suffix}.png"); plt.close(fig)
print("saved")
