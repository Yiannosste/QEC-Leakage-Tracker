"""mwpm_bits.py: plain MWPM (PyMatching on the shipped p_ij model) for every shot, stored as a logit of +-1 in
<EXT_OUT>/<run>/mwpm_logit.npy, so that it can be stacked with other decoders (benchmark.py --stack)."""
import os, sys, numpy as np, pymatching
from common import RUNS, OUT, load_run
for run in sys.argv[1:] or RUNS:
    dets, obs, dem = load_run(run); pred = pymatching.Matching.from_detector_error_model(dem).decode_batch(dets)[:, 0].astype(bool)
    os.makedirs(f"{OUT}/{run}", exist_ok=True); np.save(f"{OUT}/{run}/mwpm_logit.npy", np.where(pred, 1.0, -1.0).astype(np.float32))
    print(run, f"{(pred != obs).mean():.4f}", flush=True)
