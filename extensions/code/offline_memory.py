"""offline_memory.py: the strong classical offline decoders on the ibm_berlin memory runs, test split, same shots.

Same rules as offline_baselines.py: the p_ij model is refitted on the train shots only, nothing is tuned, test is
decoded once. Hyperedges are split ('^') into their Z-check part and X-check part, each with at most 2 detectors.
    mwpm, corr, bm   PyMatching, correlated matching, belief-matching (20 BP iterations)
    ml               exact maximum likelihood. d = 3: all checks. d = 5: Z checks only (all checks is too wide),
                     so there it does not see the X/Z correlations that corr and bm use.
Output: <OUT>/<patch>/<run>/offline_test_wrong.npz, printed error counts, <OUT>/offline_mem_<patch>_<run>.json
usage: python offline_memory.py --patch memory_d3_q85 --runs T5 T10 [--threads 1]
"""
import os, json, time, argparse
import numpy as np, stim, torch
from common import OUT, load_run, part_indices, patch_layout, paths
from offline_baselines import refit_dem
from ml_sweep import dem_errors
from learned_ml import LearnedML, project_errs

ap = argparse.ArgumentParser()
ap.add_argument("--patch", required=True); ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--names", nargs="+", default=["mwpm", "corr", "bm", "ml"])
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
from gnnrnn.data import IBM_PATCHES


def split_xz(dem, is_x):
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        d, o = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id(): d ^= {t.val}
            elif t.is_logical_observable_id(): o ^= 1
        z, x = sorted(i for i in d if not is_x[i]), sorted(i for i in d if is_x[i])
        assert len(z) <= 2 and len(x) <= 2, (z, x)
        tg = [stim.target_relative_detector_id(i) for i in z] + ([stim.target_logical_observable_id(0)] if o else [])
        xg = [stim.target_relative_detector_id(i) for i in x]
        if tg or xg:
            out.append("error", inst.args_copy()[0], tg + ([stim.target_separator()] if tg and xg else []) + xg)
    out.append("detector", [], [stim.target_relative_detector_id(len(is_x) - 1)])
    return out


for run in a.runs:
    dets, obs, dem = load_run(run, a.patch)
    lay = patch_layout(a.patch, run)
    is_x = np.array([s in IBM_PATCHES[a.patch][1] for s in lay[:, 0]])
    d = split_xz(refit_dem(dem, dets[part_indices(dets, "train")]), is_x)
    te = part_indices(dets, "test")
    if a.limit: te = te[:a.limit]
    s, y = dets[te], obs[te]
    res, wrong = {"shots": len(te)}, {}
    for n in a.names:
        t = time.time()
        if n in ("mwpm", "corr"):
            import pymatching
            c = n == "corr"
            p = pymatching.Matching.from_detector_error_model(d, enable_correlations=c).decode_batch(s, enable_correlations=c)[:, 0]
        elif n == "bm":
            from beliefmatching import BeliefMatching
            p = BeliefMatching(d, max_bp_iters=20).decode_batch(s)[:, 0]
        else:
            errs, kept = dem_errors(d), np.arange(len(lay))
            if "d5" in a.patch: errs, kept = project_errs(errs, ~is_x)
            ml = LearnedML(errs, lay[kept, 1])
            x = torch.from_numpy(s[:, kept])
            with torch.no_grad():
                p = torch.cat([ml(x[i:i + 256]) for i in range(0, len(x), 256)]).numpy() > 0
        wrong[n] = p.astype(bool) != y
        res[n] = int(wrong[n].sum()); res[n + "_s"] = round(time.time() - t, 1)
    if not a.limit:
        os.makedirs(f"{OUT}/{a.patch}/{run}", exist_ok=True)
        np.savez_compressed(f"{OUT}/{a.patch}/{run}/offline_test_wrong.npz", te=te, **wrong)
        json.dump(res, open(f"{OUT}/offline_mem_{a.patch}_{run}.json", "w"))
    print(a.patch, run, res, flush=True)
