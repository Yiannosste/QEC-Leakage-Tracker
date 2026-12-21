"""common.py: shared data access for the extension study.

Everything here reads the ibm_berlin stability runs of Lange et al. (Zenodo 23335425) exactly the way their
code does, so that train / validation / test shots are the SAME shots they used:
    * shots without any detection event are set aside and always predicted "no flip";
    * the non-trivial shots (and separately the trivial ones) are split 80/10/10 with
      numpy default_rng(42).permutation, as in gnnrnn.data.split_indices.

Paths: LT_DATA (default <repo>/data) must hold ibm_berlin/stability_d3/<run>/ and modular-gnn-rnn-decoder/.
"""
import os, sys
import numpy as np
import stim

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "code"))
import paths  # noqa: E402  (puts the old code folders and the gnnrnn package on sys.path)

STAB = os.environ.get("LT_STAB", paths.IBM_BERLIN_STAB)   # LT_STAB points at another set of runs (e.g. simulated)
OUT = os.environ.get("EXT_OUT", os.path.join(REPO, "extensions", "work"))   # large outputs, ignored by git
ALPHAS = ["0.15", "0.3", "0.45", "0.6", "0.8", "1.0"]
RUNS = ["T5", "T10", "T20", "T50", "T100"] + [f"T20_alpha{a}" for a in ALPHAS] + [f"T100_alpha{a}" for a in ALPHAS]
ANCILLAS, X_TYPE = [73, 75, 84, 93, 77, 86, 95, 97], {0, 1, 3, 4, 6, 7}


def T_of(run):
    return int(run.split("_")[0][1:])


def alpha_of(run):
    return float(run.split("alpha")[1]) if "alpha" in run else 0.0


def split_indices(n, part, seed=42, fractions=(0.8, 0.1)):
    order = np.random.default_rng(seed).permutation(n)
    n_train, n_val = int(n * fractions[0]), int(n * fractions[1])
    bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n)}
    return np.sort(order[slice(*bounds[part])])


def load_run(run, patch="stability_d3"):
    """dets [N, nd] bool, obs [N] bool, dem, in file order. patch: another ibm_berlin folder (e.g. memory_d3_q85)."""
    d = f"{STAB}/{run}" if patch == "stability_d3" else f"{paths.IBM_BERLIN}/{patch}/{run}"
    dem = stim.DetectorErrorModel.from_file(f"{d}/error_model.dem")
    dets = stim.read_shot_data_file(path=f"{d}/detection_events.b8", format="b8",
                                    num_measurements=dem.num_detectors).astype(bool)
    obs = stim.read_shot_data_file(path=f"{d}/logical_flips.b8", format="b8", num_measurements=1)[:, 0].astype(bool)
    return dets, obs, dem


def split(dets, part):
    """File-order indices of the shots in `part` ('train'|'val'|'test'), Lange et al.'s split.
    Returns (idx_nontrivial, idx_trivial)."""
    nt = np.nonzero(dets.any(axis=1))[0]
    tr = np.nonzero(~dets.any(axis=1))[0]
    return nt[split_indices(len(nt), part)], tr[split_indices(len(tr), part)]


def part_indices(dets, part):
    a, b = split(dets, part)
    return np.sort(np.concatenate([a, b]))


def detector_layout(run):
    """(stabiliser index s in 0..7, round r) of every detector, in Lange et al.'s detector order:
    Z checks at round 0, then all 8 checks for rounds 1..T-1, then Z checks at round T."""
    T = T_of(run)
    z = [i for i in range(len(ANCILLAS)) if i not in X_TYPE]
    rows = [(i, 0) for i in z] + [(i, r) for r in range(1, T) for i in range(len(ANCILLAS))] + [(i, T) for i in z]
    return np.array(rows, dtype=np.int64)


def patch_layout(patch, run):
    """(check index, round) of every detector for any ibm_berlin patch, Lange et al.'s order."""
    if patch == "stability_d3":
        return detector_layout(run)
    sys.path.insert(0, paths.GNNRNN_REPO)
    from gnnrnn.data import IBM_PATCHES
    anc, xt = IBM_PATCHES[patch]
    T = T_of(run); z = [i for i in range(len(anc)) if i not in xt]
    rows = [(i, 0) for i in z] + [(i, r) for r in range(1, T) for i in range(len(anc))] + [(i, T) for i in z]
    return np.array(rows, dtype=np.int64)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def mcnemar(fail_a, fail_b):
    """Exact two-sided McNemar: returns (shots only a gets right, shots only b gets right, p)."""
    from scipy.stats import binomtest
    b = int((~fail_a & fail_b).sum()); c = int((fail_a & ~fail_b).sum())
    return b, c, (float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0)


def paired_rel_ci(fail_x, fail_a, n_boot=2000, seed=0):
    """Relative change of P_fail (x vs a) with a paired bootstrap 95 % interval."""
    rng = np.random.default_rng(seed); n = len(fail_x)
    fx, fa = fail_x.astype(np.float64), fail_a.astype(np.float64)
    r0 = fx.mean() / fa.mean() - 1
    rs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n); rs.append(fx[i].mean() / max(fa[i].mean(), 1e-12) - 1)
    return r0, np.percentile(rs, 2.5), np.percentile(rs, 97.5)
