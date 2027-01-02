"""willow_io.py: read Google's Willow 105-qubit surface-code memory data (Zenodo 13273331).

Layout: <root>/<patch>/<X|Z>/r<cycles>/ with circuit_ideal.stim, circuit_noisy_si1000.stim, detection_events.b8,
obs_flips_actual.b8, metadata.json and decoding_results/<pathway>/{error_model.dem, obs_flips_predicted.b8}.
Patches: 9 at d = 3, 4 at d = 5, 1 at d = 7. Cycles 1 to 250. Google's pathways: correlated matching, Harmony and
Libra (ensembles of 51 correlated matchers), with SI1000 or RL-optimized priors.
"""
import os, json, glob
import numpy as np, stim

ROOT = os.environ.get("WILLOW_ROOT", os.path.join(os.path.dirname(__file__), "..", "data", "willow", "google_105Q_surface_code_d3_d5_d7"))
PATHWAYS = ["correlated_matching_decoder_with_si1000_prior", "correlated_matching_decoder_with_rl_optimized_prior",
            "harmony_decoder_with_si1000_prior", "harmony_decoder_with_rl_optimized_prior", "libra_decoder_with_rl_optimized_prior"]


def experiments(d=None, basis=None, cycles=None):
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "d*_at_q*", "[XZ]", "r*"))):
        m = json.load(open(os.path.join(p, "metadata.json")))
        if (d is None or m["distance"] == d) and (basis is None or m["basis"] == basis) and (cycles is None or m["rounds"] == cycles):
            out.append(dict(path=p, patch=p.split(os.sep)[-3], **{k: m[k] for k in ("basis", "rounds", "shots", "distance")}))
    return out


def fix_coords(c: stim.Circuit) -> stim.Circuit:
    """Google's final-round detectors carry a list of (x, y, t) triples: the data qubits, then the check last.
    CodeGraph and QubitGraph expect one (x, y, t) per detector at the check's position, so keep the check's (x, y)
    and the final round's t."""
    out = stim.Circuit()
    for ins in c:
        if ins.name == "DETECTOR" and len(ins.gate_args_copy()) > 3:
            g = ins.gate_args_copy(); out.append("DETECTOR", ins.targets_copy(), [g[-3], g[-2], g[2]])
        else:
            out.append(ins)
    return out


def load(path):
    """Returns circuit_ideal, circuit_noisy_si1000 (detector coordinates fixed), detection events [N, D] bool, actual flips [N] bool."""
    ci = fix_coords(stim.Circuit.from_file(os.path.join(path, "circuit_ideal.stim")))
    cn = fix_coords(stim.Circuit.from_file(os.path.join(path, "circuit_noisy_si1000.stim")))
    D = stim.read_shot_data_file(path=os.path.join(path, "detection_events.b8"), format="b8", num_detectors=ci.num_detectors)
    O = stim.read_shot_data_file(path=os.path.join(path, "obs_flips_actual.b8"), format="b8", num_observables=1)[:, 0]
    return ci, cn, D.astype(bool), O.astype(bool)


def google(path, pathway):
    """Google's prediction and its prior (DEM) for one pathway."""
    q = os.path.join(path, "decoding_results", pathway)
    pred = stim.read_shot_data_file(path=os.path.join(q, "obs_flips_predicted.b8"), format="b8", num_observables=1)[:, 0].astype(bool)
    return pred, stim.DetectorErrorModel.from_file(os.path.join(q, "error_model.dem"))


if __name__ == "__main__":
    for e in experiments(d=7, basis="Z", cycles=10) + experiments(d=7, basis="Z", cycles=250):
        ci, cn, D, O = load(e["path"])
        print(e["patch"], e["basis"], e["rounds"], D.shape, "flip rate", O.mean().round(4))
        for pw in PATHWAYS:
            pr, dem = google(e["path"], pw); print(f"  {pw}: error {np.mean(pr != O):.4f}")
