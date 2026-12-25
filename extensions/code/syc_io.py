"""syc_io.py: read Google's Sycamore surface-code data (Zenodo 6804040) straight from the zip.

One folder per experiment, surface_code_b<X|Z>_d<3|5>_r<rounds>_center_<x>_<y>, 50 000 shots, rounds 1, 3, ..., 25.
Folds follow Google and AlphaQubit: fold "even" trains on the even shots and is tested on the odd ones, fold "odd"
the other way round. The shipped pij_from_even_for_odd.dem was fitted on the even shots only, so it is safe to start
from it in fold "even".
"""
import os, re, zipfile
import numpy as np, stim

ZIP = os.environ.get("SYC_ZIP", "google_qec3v5_experiment_data.zip")
_z = None


def zf():
    global _z
    if _z is None: _z = zipfile.ZipFile(ZIP)
    return _z


def experiments():
    """{(basis, d, center): {rounds: folder}}"""
    out = {}
    for n in zf().namelist():
        m = re.search(r"^(.*surface_code_b([XZ])_d(\d)_r(\d+)_center_(\d+)_(\d+))/circuit_ideal\.stim$", n)
        if m: out.setdefault((m[2], int(m[3]), f"{m[5]}_{m[6]}"), {})[int(m[4])] = m[1]
    return out


def _bits(folder, name, n):
    names = set(zf().namelist())
    if f"{folder}/{name}.b8" in names:
        b = np.frombuffer(zf().read(f"{folder}/{name}.b8"), np.uint8).reshape(-1, (n + 7) // 8)
        return np.unpackbits(b, axis=1, bitorder="little")[:, :n].astype(bool)
    t = np.frombuffer(zf().read(f"{folder}/{name}.01"), np.uint8)
    t = t[(t == 48) | (t == 49)] - 48
    return t.reshape(-1, n).astype(bool)


def _coords(folder):
    """(x, y) of the check and time of every detector. Final detectors may list several triples, the check is last."""
    c = stim.Circuit(zf().read(f"{folder}/circuit_ideal.stim").decode())
    co = c.get_detector_coordinates(); g = [co[i] for i in range(c.num_detectors)]
    return [(x[-3], x[-2]) if len(x) > 3 else (x[0], x[1]) for x in g], np.array([x[2] for x in g])


def load(runs, d, rounds):
    """runs: {rounds: folder} of one experiment. Returns detection events [N, D], actual flips [N], layout [D, 2] = (check, round), is_basis [n_checks]: the checks that
    are fixed at the start, i.e. of the type that protects the measured observable."""
    folder = runs[rounds]
    ids = {p: i for i, p in enumerate(sorted(set(_coords(runs[max(runs)])[0])))}      # r = 1 has only half the checks
    xy, t = _coords(folder); lv = np.unique(t); nd = len(xy)
    assert nd == rounds * (d * d - 1) and len(lv) == rounds + 1 and len(ids) == d * d - 1, (folder, nd, lv, len(ids))
    lay = np.stack([[ids[p] for p in xy], np.searchsorted(lv, t)], 1)
    assert len(set(map(tuple, lay))) == nd
    basis = np.zeros(len(ids), bool); basis[lay[lay[:, 1] == 0, 0]] = True
    assert basis.sum() == (d * d - 1) // 2 and set(lay[lay[:, 1] == rounds, 0]) == set(np.nonzero(basis)[0])
    return _bits(folder, "detection_events", nd), _bits(folder, "obs_flips_actual", 1)[:, 0], lay, basis


def dem(folder, fold):
    n = "pij_from_even_for_odd.dem" if fold == "even" else "pij_from_odd_for_even.dem"
    return stim.DetectorErrorModel(zf().read(f"{folder}/{n}").decode())


def split(n, fold, n_val=5120, seed=0):
    """train, val (both from the training half) and test shot indices."""
    i = np.arange(n); half = i[i % 2 == (0 if fold == "even" else 1)]; test = i[i % 2 == (1 if fold == "even" else 0)]
    p = np.random.default_rng(seed).permutation(half)
    return np.sort(p[n_val:]), np.sort(p[:n_val]), test


def google_predictions(folder):
    """{decoder: predicted flips [N]} of the decoders in Google's paper (cross-fitted in the same even/odd way)."""
    out = {}
    for n in zf().namelist():
        m = re.match(re.escape(folder) + r"/(obs_flips_predicted_by_(\w+))\.(01|b8)$", n)
        if m: out[m[2]] = _bits(folder, m[1], 1)[:, 0]
    return out


def ler(errors, shots, rounds, rmin=3):
    """Logical error per round from a straight-line fit of log(1 - 2 E) over the rounds >= rmin,
    each point weighted by 1 / sigma. With rmin = 3 this gives the published tensor network numbers."""
    r = np.array(rounds); k = r >= rmin
    E = np.array(errors)[k] / np.array(shots)[k]; F = 1 - 2 * E
    w = F * np.sqrt(np.array(shots)[k]) / np.sqrt(E * (1 - E))                          # 1 / sigma of log F
    return 0.5 * (1 - np.exp(np.polyfit(r[k], np.log(F), 1, w=w)[0]))


if __name__ == "__main__":
    # Check of the metric before any training: Google's own predictions must give the published numbers.
    # d = 3: tensor network 3.028 %, d = 5: 2.915 % per round (AlphaQubit paper).
    acc = {}
    for (b, d, ce), runs in experiments().items():
        rs = sorted(runs); e = {}
        for r in rs:
            _, y, _, _ = load(runs, d, r)
            for k, p in google_predictions(runs[r]).items(): e.setdefault(k, []).append(((p != y).sum(), len(y)))
        for k, v in e.items():
            for rmin in (1, 3, 5):
                acc.setdefault((d, k, rmin), []).append(ler([x[0] for x in v], [x[1] for x in v], rs, rmin))
    for k in sorted(acc): print(k, f"{100 * np.mean(acc[k]):.3f} %  over {len(acc[k])} experiments")
