"""offline_baselines.py: the strongest offline decoders on the ibm_berlin stability runs, same split as everything else.

Noise model. The shipped p_ij DEM was calibrated on ALL shots of a run, test shots included. Here every run's
DEM is refitted on its TRAIN shots only (same error structure, same closed-form p_ij estimator as Lange et al.,
Appendix E of arXiv:2502.17722). Every decoder below uses that train-fitted DEM.

Decoders (suffix _tr = train-fitted DEM):
    mwpm_tr    PyMatching
    corr_tr    PyMatching with correlations (two-pass correlated matching)
    bm_tr      belief-matching (BP on the full DEM, then matching with the BP posteriors)
    bposd_tr   BP-OSD (ldpc, min-sum BP + OSD-CS order 10)
    tess_tr    Tesseract (A* search for the most likely error); off by default, too slow at T = 100 and never above ml_tr
    ml_tr      exact maximum likelihood (ml_sweep.py): the optimum for this DEM; soft output
Only the test shots are decoded by default (--parts val test for stacking a soft decoder such as ml_tr).
Output: <EXT_OUT>/<run>/<name>_logit.npy (file order, 0 for shots not decoded), read by benchmark.py.
"""
import os, sys, time, json, argparse
from collections import defaultdict
from itertools import combinations
import numpy as np, stim, torch
from common import RUNS, OUT, load_run, part_indices, T_of, paths

HARD = 8.0   # logit magnitude given to hard decisions


def refit_dem(dem, events):
    """Same structure as `dem`, probabilities from the detection-event correlators of `events`."""
    insts = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = set(), set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id(): dets ^= {t.val}
            elif t.is_logical_observable_id(): obs ^= {t.val}
        insts.append((inst, tuple(sorted(dets))))
    by_size = defaultdict(set)
    for _, d in insts: by_size[len(d)].add(d)
    spins = 1.0 - 2.0 * np.asarray(events, dtype=np.float64)
    cache, probs = {}, {}

    def corr(ds):
        if ds not in cache: cache[ds] = float(np.prod(spins[:, list(ds)], axis=1).mean())
        return cache[ds]

    def prob(ds):
        if ds in probs: return probs[ds]
        n = len(ds); sub = lambda k: [tuple(sorted(c)) for c in combinations(ds, k)]
        num = np.prod([corr(s) for k in range(1, n + 1, 2) for s in sub(k)])
        den = np.prod([corr(s) for k in range(2, n + 1, 2) for s in sub(k)])
        if n == 1: ratio = num
        elif den == 0 or num / den < 0: probs[ds] = 0.0; return 0.0
        else: ratio = (num / den) ** (1 / 2 ** (n - 1))
        c = 1.0
        for size in range(n + 1, 5):
            for big in by_size[size]:
                if set(ds) <= set(big) and (v := prob(big)) < 0.5: c /= 1 - 2 * v
        probs[ds] = 0.5 - 0.5 * ratio * c
        return probs[ds]

    out = stim.DetectorErrorModel()
    for inst, ds in insts:
        p = prob(ds) if 1 <= len(ds) <= 4 else 0.0
        out.append("error", min(max(p, 1e-10), 0.5 - 1e-10), inst.targets_copy())
    return out


def decompose_like(dem, run):
    """The shipped DEM has undecomposed hyperedges (3 or 4 detectors). Correlated matching and belief-matching need
    each one split into graph-like pieces ('^'). The error structure is exactly that of the stability template circuit,
    so each instruction takes the decomposition stim gives for the same (detectors, observable) in the template."""
    sys.path.insert(0, paths.GNNRNN_REPO)
    from gnnrnn import circuits
    tmpl = circuits.stability_circuit(T_of(run), 1e-3).detector_error_model(decompose_errors=True)
    def xor_key(ts):
        d, o = set(), 0
        for t in ts:
            if t.is_relative_detector_id(): d ^= {t.val}
            elif t.is_logical_observable_id(): o ^= 1
        return tuple(sorted(d)), o
    best = {}
    for inst in tmpl.flattened():
        if inst.type == "error":
            k = xor_key(inst.targets_copy()); p = inst.args_copy()[0]
            if k not in best or p > best[k][0]: best[k] = (p, inst.targets_copy())
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type != "error": continue
        out.append("error", inst.args_copy()[0], best[xor_key(inst.targets_copy())][1])
    return out


def decoders(dem, names):
    """name -> function(dets [n, nd] bool) -> logit [n]."""
    import pymatching
    f = {}
    if "mwpm_tr" in names:
        m = pymatching.Matching.from_detector_error_model(dem)
        f["mwpm_tr"] = lambda d: HARD * (2 * m.decode_batch(d)[:, 0].astype(float) - 1)
    if "corr_tr" in names:
        mc = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        f["corr_tr"] = lambda d: HARD * (2 * mc.decode_batch(d, enable_correlations=True)[:, 0].astype(float) - 1)
    if "bm_tr" in names:
        from beliefmatching import BeliefMatching
        bm = BeliefMatching(dem, max_bp_iters=20)
        f["bm_tr"] = lambda d: HARD * (2 * bm.decode_batch(d)[:, 0].astype(float) - 1)
    if "bposd_tr" in names:
        from beliefmatching.belief_matching import detector_error_model_to_check_matrices
        from ldpc import BpOsdDecoder
        cm = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        dec = BpOsdDecoder(cm.check_matrix, error_channel=list(cm.priors), max_iter=30, bp_method="minimum_sum",
                           ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=10)
        L = cm.observables_matrix
        def run_bposd(d):
            out = np.empty(len(d))
            for i, s in enumerate(d.astype(np.uint8)):
                e = dec.decode(s); out[i] = (L @ e)[0] % 2
            return HARD * (2 * out - 1)
        f["bposd_tr"] = run_bposd
    if "tess_tr" in names:
        import tesseract_decoder.tesseract as tess
        cfg = tess.TesseractConfig(dem=dem, det_beam=50)
        td = cfg.compile_decoder()
        def run_tess(d):
            out = np.empty(len(d))
            for i, s in enumerate(d):
                out[i] = td.decode(s)[0]
            return HARD * (2 * out - 1)
        f["tess_tr"] = run_tess
    if "ml_tr" in names:
        from ml_sweep import MLSweep
        ml = MLSweep(dem)
        f["ml_tr"] = lambda d: ml.llr(d, batch=400)
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--names", nargs="*", default=["mwpm_tr", "corr_tr", "bm_tr", "bposd_tr", "ml_tr"])
    ap.add_argument("--parts", nargs="*", default=["test"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for run in a.runs:
        dets, obs, dem = load_run(run)
        os.makedirs(f"{OUT}/{run}", exist_ok=True)
        path = f"{OUT}/{run}/dem_train.dem"
        if not os.path.exists(path):
            decompose_like(refit_dem(dem, dets[part_indices(dets, "train")]), run).to_file(path)
        dem_tr = stim.DetectorErrorModel.from_file(path)
        idx = np.sort(np.concatenate([part_indices(dets, p) for p in a.parts]))
        nz = idx[dets[idx].any(1)]                      # trivial shots: every decoder says "no flip"
        for name, fn in decoders(dem_tr, a.names).items():
            fout = f"{OUT}/{run}/{name}_logit.npy"
            if os.path.exists(fout):
                continue
            t = time.time(); logit = np.zeros(len(dets)); logit[idx] = -HARD
            logit[nz] = fn(dets[nz])
            np.save(fout, logit)
            te = part_indices(dets, a.parts[-1])
            print(f"{run} {name}: {time.time() - t:.0f} s, {a.parts[-1]} P_fail {((logit[te] > 0) != obs[te]).mean():.4f}", flush=True)
