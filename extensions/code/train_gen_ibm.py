"""train_gen_ibm.py: fine-tune a simulation-trained GenNet on the ibm_berlin memory runs.

Same splits as Lange et al. (seed 42, 80/10/10, trivial and non-trivial shots split apart). Each step draws a
batch of real training shots of one duration; with probability --dem_frac the batch instead comes from that
duration's calibrated detector error model, which keeps the network from forgetting what it learned in
simulation. The checkpoint is chosen on the validation split. --final 1 scores the test split once.
The CodeGraph of a patch is built from its calibrated DEM and the chip coordinates rotated by 45 degrees into the
frame of Stim's rotated surface code (Lange et al.'s _ibm_coords with rotate=True), so the direction sectors
mean the same thing as in simulation.
usage: python train_gen_ibm.py --patch memory_d3_q36 --init ../work/models/g1.pt --tag gi_q36 [--final 1]
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F, stim
from common import OUT, paths, split_indices, wilson
from gennet import GenNet, CodeGraph
from gnnrnn.data import IBM_PATCHES, _ibm_coords

ap = argparse.ArgumentParser(); ap.add_argument("--patch", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--init", default=""); ap.add_argument("--rounds", type=int, nargs="+", default=[5, 10, 20, 30, 50])
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--dem_frac", type=float, default=0.25); ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--final", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--blocks", type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
anc, xt = IBM_PATCHES[a.patch]; root = f"{paths.IBM_BERLIN}/{a.patch}"

data = {}
for T in a.rounds:
    dem = stim.DetectorErrorModel.from_file(f"{root}/T{T}/error_model.dem")
    nd = dem.num_detectors
    dets = stim.read_shot_data_file(path=f"{root}/T{T}/detection_events.b8", format="b8", num_measurements=nd).astype(bool)
    obs = stim.read_shot_data_file(path=f"{root}/T{T}/logical_flips.b8", format="b8", num_measurements=1)[:, 0].astype(bool)
    nt, tv = np.nonzero(dets.any(1))[0], np.nonzero(~dets.any(1))[0]
    part = {p: (nt[split_indices(len(nt), p)], tv[split_indices(len(tv), p)]) for p in ("train", "val", "test")}
    g = CodeGraph(dem, _ibm_coords(anc, xt, T, rotate=True))
    data[T] = dict(dets=dets, obs=obs, part=part, g=g, gt=g.tensors(), sampler=dem.compile_sampler(seed=a.seed * 100 + T))

if a.init:
    ck = torch.load(a.init); net = GenNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"])
else:
    net = GenNet(a.hidden, a.blocks)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)


@torch.no_grad()
def evaluate(part):
    """Fails over ALL shots of the part (trivial shots count as 'no flip', as in Lange et al.)."""
    net.eval(); res = {}
    for T, x in data.items():
        nt, tv = x["part"][part]; wrong = int(x["obs"][tv].sum())
        for s in range(0, len(nt), 1024):
            ix = nt[s:s + 1024]; lg = net(torch.from_numpy(x["g"].featurize(x["dets"][ix])), x["gt"])
            wrong += int(((lg > 0).numpy() != x["obs"][ix]).sum())
        res[T] = (wrong, len(nt) + len(tv))
    net.train(); return res


os.makedirs(f"{OUT}/models", exist_ok=True)
r0 = evaluate("val"); print("val before fine-tuning", {T: round(w / n, 4) for T, (w, n) in r0.items()}, flush=True)
best, hist, t0 = 1e9, [], time.time()
for step in range(1, a.steps + 1):
    for gr in opt.param_groups: gr["lr"] = a.lr * min(1, step / 200) * 0.5 * (1 + np.cos(np.pi * step / a.steps))
    T = a.rounds[rng.integers(len(a.rounds))]; x = data[T]
    if rng.random() < a.dem_frac:
        D, O, _ = x["sampler"].sample(4 * a.bs); keep = D.any(1); D, O = D[keep][:a.bs], O[keep][:a.bs, 0]
    else:
        ix = np.sort(rng.choice(x["part"]["train"][0], a.bs, replace=False)); D, O = x["dets"][ix], x["obs"][ix]
    loss = F.binary_cross_entropy_with_logits(net(torch.from_numpy(x["g"].featurize(D)), x["gt"]), torch.from_numpy(O.astype(np.float32)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % a.eval_every == 0:
        r = evaluate("val"); score = float(np.mean([w / n for w, n in r.values()]))
        hist.append(dict(step=step, val={T: w / n for T, (w, n) in r.items()}))
        print(f"step {step} ({(time.time() - t0) / 60:.0f} min) val " + " ".join(f"T{T}:{w / n:.4f}" for T, (w, n) in r.items()), flush=True)
        if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
        json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)
if a.final:
    net.load_state_dict(torch.load(f"{OUT}/models/{a.tag}.pt")["state_dict"]); test = evaluate("test")
    res = {T: dict(fails=w, shots=n, pfail=w / n, ci=wilson(w, n)) for T, (w, n) in test.items()}
    json.dump(res, open(f"{OUT}/models/{a.tag}_test.json", "w"), indent=1)
    ship = {r["rounds"]: r for r in json.load(open(f"{paths.GNNRNN_REPO}/results/ibm_{a.patch}.json")) if r["decoder"] == "nn"}
    for T, r in res.items():
        print(f"TEST T{T}: GenNet {r['pfail']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]  GNN-RNN {ship[T]['p_L']:.4f}  on {r['shots']}", flush=True)
