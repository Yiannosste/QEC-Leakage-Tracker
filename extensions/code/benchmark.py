"""benchmark.py: all decoders on the SAME held-out test shots (Lange et al.'s 10 % test split, seed 42).

Decoders (per-shot logits for "the logical outcome is flipped", file order, in <EXT_OUT>/<run>/<name>_logit.npy):
    mwpm     PyMatching on the shipped p_ij model (computed here)
    gnn      Lange et al.'s released ibm_stability_d3.pt (eval_gnnrnn.py)
    others   anything given with --decoders (e.g. vote_v1 hmm_K4_e1_d1)
--stack a b : also report the average of the logits of a and b (weights fitted on the val split only).
Output: extensions/results/<out>.json and a markdown table on stdout.
"""
import os, sys, json, argparse
import numpy as np, pymatching
from common import RUNS, OUT, REPO, load_run, part_indices, mcnemar, wilson, paired_rel_ci

ap = argparse.ArgumentParser()
ap.add_argument("--decoders", nargs="*", default=[]); ap.add_argument("--runs", nargs="*", default=RUNS)
ap.add_argument("--part", default="test"); ap.add_argument("--out", default="benchmark")
ap.add_argument("--stack", nargs="*", action="append", default=[])
ap.add_argument("--no_gnn", type=int, default=0); ap.add_argument("--ref", default="gnn")
a = ap.parse_args()


def fit_stack(L, y):
    """Logistic regression on logits (val split): returns weights w, b."""
    import torch
    X = torch.tensor(np.clip(L, -30, 30), dtype=torch.float32); t = torch.tensor(y, dtype=torch.float32)
    w = torch.ones(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, t); l.backward(); return l
    opt.step(closure); return w.detach().numpy(), float(b.detach())


rows, fails = [], {}
for run in a.runs:
    dets, obs, dem = load_run(run); te = part_indices(dets, a.part); va = part_indices(dets, "val")
    F = {"mwpm": pymatching.Matching.from_detector_error_model(dem).decode_batch(dets[te])[:, 0].astype(bool) != obs[te]}
    logit = {n: np.load(f"{OUT}/{run}/{n}_logit.npy") for n in ([] if a.no_gnn else ["gnn"]) + a.decoders}
    for n, l in logit.items(): F[n] = (l[te] > 0) != obs[te]
    for n in {m for c in a.stack for m in c} - set(logit): logit[n] = np.load(f"{OUT}/{run}/{n}_logit.npy")
    for combo in a.stack:
        Lv = np.stack([logit[n][va] for n in combo], 1); w, b = fit_stack(Lv, obs[va])
        Lt = np.clip(np.stack([logit[n][te] for n in combo], 1), -30, 30)
        F["+".join(combo)] = ((Lt @ w + b) > 0) != obs[te]
    row = dict(run=run, shots=len(te))
    for n, f in F.items():
        lo, hi = wilson(int(f.sum()), len(f)); row[n] = dict(pfail=float(f.mean()), lo=lo, hi=hi, fails=int(f.sum()))
    rows.append(row)
    for n, f in F.items(): fails.setdefault(n, []).append(f)

names = list(fails)
pooled = {}
for n in names:
    for ref in ("mwpm", a.ref):
        if n == ref: continue
        x, r = np.concatenate(fails[n]), np.concatenate(fails[ref]); b, c, p = mcnemar(x, r)
        pooled[f"{n}_vs_{ref}"] = dict(only_first_right=b, only_second_right=c, p=p)
per_run = {}
for i, row in enumerate(rows):
    for n in names:
        if n in ("mwpm", a.ref): continue
        b, c, p = mcnemar(fails[n][i], fails[a.ref][i]); rel, lo, hi = paired_rel_ci(fails[n][i], fails[a.ref][i])
        per_run.setdefault(n, {})[row["run"]] = dict(only_first_right=b, only_ref_right=c, p=p, rel=rel, rel_lo=lo, rel_hi=hi)
os.makedirs(f"{REPO}/extensions/results", exist_ok=True)
json.dump(dict(part=a.part, rows=rows, pooled_mcnemar=pooled, vs_gnn_per_run=per_run), open(f"{REPO}/extensions/results/{a.out}.json", "w"), indent=1)

print(f"part = {a.part}\n| run | shots | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(names))
for row in rows:
    print(f"| {row['run']} | {row['shots']} | " + " | ".join(f"{row[n]['pfail']:.4f}" for n in names) + " |")
print("| total failures | " + str(sum(r["shots"] for r in rows)) + " | " + " | ".join(str(sum(r[n]["fails"] for r in rows)) for n in names) + " |")
print("\npooled McNemar (shots only first right / only second right, exact p):")
for k, v in pooled.items(): print(f"  {k}: {v['only_first_right']} / {v['only_second_right']}  p = {v['p']:.2e}")
for n, d in per_run.items():
    print(f"\n{n} vs {a.ref} per run (relative change of P_fail, paired bootstrap 95 %):")
    for run, v in d.items(): print(f"  {run}: {v['rel'] * 100:+.1f} % [{v['rel_lo'] * 100:+.1f}, {v['rel_hi'] * 100:+.1f}]  {v['only_first_right']} / {v['only_ref_right']}  p = {v['p']:.3g}")
