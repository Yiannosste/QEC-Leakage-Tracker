"""willow_sim.py: simulate Willow-like shots with leakage, for training LeakFlag on Google's circuits.

Google ships each experiment with circuit_noisy_si1000.stim. Its detection rate is well below the hardware's
(about 0.028 vs 0.067 per detector at d = 5), so I scale every noise probability by one factor per patch and
basis, chosen so the simulated detection rate matches the hardware's on calibration shots only
(shots [0, 2000) of the 10-cycle run, never used for testing). Leakage then comes on top, from leaky_sampler.
"""
import numpy as np, stim
from willow_io import experiments, load

NOISE = {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2"}


def scale_noise(c: stim.Circuit, s: float) -> stim.Circuit:
    out = stim.Circuit()
    for ins in c:
        if isinstance(ins, stim.CircuitRepeatBlock):
            out.append(stim.CircuitRepeatBlock(ins.repeat_count, scale_noise(ins.body_copy(), s)))
        elif ins.name in NOISE:
            out.append(ins.name, ins.targets_copy(), [min(a * s, 0.5 if ins.name != "DEPOLARIZE1" else 0.75) for a in ins.gate_args_copy()])
        elif ins.name in ("M", "MR", "MX", "MY") and ins.gate_args_copy():
            out.append(ins.name, ins.targets_copy(), [min(a * s, 0.5) for a in ins.gate_args_copy()])
        else:
            out.append(ins)
    return out


def calibrate(patch, basis, n_cal=2000, iters=12):
    """Noise scale for one patch and basis from the 10-cycle run's first n_cal shots."""
    e = experiments(basis=basis, cycles=10); e = [x for x in e if x["patch"] == patch][0]
    _, cn, D, _ = load(e["path"]); target = D[:n_cal].mean()
    lo, hi = 0.5, 6.0
    for i in range(iters):
        s = (lo + hi) / 2; d = scale_noise(cn, s).compile_detector_sampler(seed=i).sample(4000).mean()
        lo, hi = (s, hi) if d < target else (lo, s)
    return (lo + hi) / 2, float(target)


if __name__ == "__main__":
    import json, os
    from common import OUT
    res = {}
    pats = sorted({e["patch"] for e in experiments(cycles=10)})
    for p in pats:
        for b in ("X", "Z"):
            s, t = calibrate(p, b); res[f"{p}_{b}"] = dict(scale=s, det_rate=t); print(p, b, f"scale {s:.2f} det rate {t:.4f}", flush=True)
    json.dump(res, open(f"{OUT}/willow_noise_scale.json", "w"), indent=1)
