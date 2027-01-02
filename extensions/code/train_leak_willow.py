"""train_leak_willow.py: train LeakFlag on simulated shots of Google's own Willow circuits.

Circuits: circuit_noisy_si1000.stim of the 10- and 13-cycle runs of every d = 3 and d = 5 patch, noise scaled per
patch and basis to the hardware detection rate (willow_sim.py), plus leakage from leaky_sampler with p_L and tau
drawn from a grid. No hardware labels are used, and d = 7 is never seen in training.
Validation: simulated shots (seeds 10^6 + 70 + i) of d = 3, 5 and 7 at 10 cycles, mean BCE of the leak flags.
usage: python train_leak_willow.py --tag lfw1 --init ../models/lf1.pt --hours 2
"""
import os, json, time, argparse
import multiprocessing as mp
from collections import deque
import numpy as np, torch, torch.nn.functional as F
from common import OUT
from gennet import CodeGraph
from leakflag import LeakFlag, QubitGraph
from leaky_sampler import LeakySampler
from willow_io import experiments, load
from willow_sim import scale_noise

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--init", default="")
ap.add_argument("--hours", type=float, default=2.0); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--causal", type=int, default=0); ap.add_argument("--look", type=int, default=1); ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--pLs", type=float, nargs="+", default=[0, 5e-4, 1e-3, 2e-3, 4e-3]); ap.add_argument("--taus", type=float, nargs="+", default=[1.5, 3.0, 6.0])
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--eval_every", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
SCALE = json.load(open(f"{OUT}/willow_noise_scale.json"))
TRAIN = [e for e in experiments(cycles=10) + experiments(cycles=13) if e["distance"] in (3, 5)]
VAL = [e for e in experiments(cycles=10) if e["patch"] in ("d3_at_q6_7", "d5_at_q6_5", "d7_at_q6_7") and e["basis"] == "Z"]
_C = {}


def setup(e):
    k = e["path"]
    if k not in _C:
        _, cn, _, _ = load(e["path"]); c = scale_noise(cn, SCALE[f"{e['patch']}_{e['basis']}"]["scale"])
        g = CodeGraph(cn.detector_error_model()); qg = QubitGraph(cn, g)
        _C[k] = (LeakySampler(c), g, g.tensors(), qg, torch.from_numpy(qg.B), torch.from_numpy(qg.is_measure))
    return _C[k]


def make_batch(i):
    rng = np.random.default_rng(a.seed * 10**9 + i); e = TRAIN[rng.integers(len(TRAIN))]
    pL, tau = a.pLs[rng.integers(len(a.pLs))], a.taus[rng.integers(len(a.taus))]
    S, g, gt, qg, B, ism = setup(e)
    D, O, L = S.sample(a.bs, pL, tau, seed=int(rng.integers(2**62)))
    return e, D, L[:, qg.qubits, :]


if __name__ == "__main__":
    val = []
    for i, e in enumerate(VAL):
        for j, (pL, tau) in enumerate([(1e-3, 3.0), (0.0, 3.0)]):
            S, g, gt, qg, B, ism = setup(e); D, O, L = S.sample(640, pL, tau, seed=10**6 + 70 + 2 * i + j)
            val.append((e["path"], f"d{e['distance']}_pL{pL:g}", D, L[:, qg.qubits, :]))
    net = LeakFlag(a.hidden, 3, causal=bool(a.causal), look=a.look, skip=bool(a.skip), act="gelu")
    if a.init: print("init:", net.load_state_dict(torch.load(a.init)["state_dict"], strict=False))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    @torch.no_grad()
    def evaluate():
        net.eval(); out = {}
        for k, name, D, L in val:
            S, g, gt, qg, B, ism = _C[k]
            pr = torch.sigmoid(torch.cat([net(torch.from_numpy(g.featurize(D[s:s + 100])), gt, B, ism, L.shape[2]) for s in range(0, len(D), 100)]))
            y = torch.from_numpy(L.astype(np.float32)); out[name] = float(F.binary_cross_entropy(pr, y))
        net.train(); return out

    os.makedirs(f"{OUT}/models", exist_ok=True); LAST = f"{OUT}/models/{a.tag}_last.pt"
    best, hist, t0, step = 1e9, [], time.time(), 0
    if os.path.exists(LAST):
        st = torch.load(LAST); net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"]); best, hist, step = st["best"], st["hist"], st["step"]
        t0 = time.time() - 3600 * st["hours"]; print("resumed at", step, flush=True)
    r0 = evaluate(); print("start val", {k: round(v, 5) for k, v in r0.items()}, flush=True)
    with mp.get_context("fork").Pool(1) as pool:
        q = deque(); i = step * 7
        while True:
            while len(q) < 6: q.append(pool.apply_async(make_batch, (i,))); i += 1
            e, D, L = q.popleft().get(); S, g, gt, qg, B, ism = setup(e)
            frac = (time.time() - t0) / (3600 * a.hours)
            for gr in opt.param_groups: gr["lr"] = a.lr * min(1, step / 200) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1))))
            lg = net(torch.from_numpy(g.featurize(D)), gt, B, ism, L.shape[2])
            loss = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(L.astype(np.float32)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
            if step % a.eval_every == 0 or frac >= 1:
                r = evaluate(); score = float(np.mean(list(r.values())))
                hist.append(dict(step=step, hours=(time.time() - t0) / 3600, val=r))
                print(f"step {step} ({hist[-1]['hours']:.2f} h) val bce {score:.5f} | " + " ".join(f"{k2} {v:.5f}" for k2, v in r.items()), flush=True)
                if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
                torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), best=best, hist=hist, step=step, hours=(time.time() - t0) / 3600), LAST)
                json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)
            if frac >= 1: break
