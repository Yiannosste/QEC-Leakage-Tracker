"""train_gen_ibm.py: train one size-independent GenNet+M on the ibm_berlin memory runs (all patches at once).

Same splits as Lange et al. (seed 42, 80/10/10, trivial and non-trivial shots split apart). Each step picks one
(patch, duration) and draws a batch of real training shots; with probability --dem_frac the batch comes from that
run's calibrated detector error model instead (more data, same noise picture). The checkpoint is chosen on the mean
validation failure rate. --final 1 scores the test split once and writes MWPM and the GNN-RNN next to it.

Graph: CodeGraph from the calibrated DEM and the chip coordinates rotated by 45 degrees (Lange et al.'s
_ibm_coords, rotate=True) and then mirrored in x. With the mirror the 8 direction sectors line up with Stim's
rotated d=3 memory graph (same neighbour counts per sector, same sectors carry the logical observable), so a
simulation checkpoint can be used as a start (--init). GenNet+M gets the MWPM decision on the calibrated DEM as
input and learns when to overturn it.
usage: python train_gen_ibm.py --tag gmi1 --hours 3 [--patches memory_d3_q36 ...] [--init ckpt] [--final 1]
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F, stim
from common import OUT, paths, split_indices, wilson
from gennet import GenNet, CodeGraph, MatchFeatures
from gnnrnn.data import IBM_PATCHES, _ibm_coords

ALL = ["memory_d3_q36", "memory_d3_q85", "memory_d5_q85"]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--patches", nargs="+", default=ALL)
ap.add_argument("--init", default=""); ap.add_argument("--rounds", type=int, nargs="+", default=[5, 10, 20, 30, 50])
ap.add_argument("--hours", type=float, default=3.0); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dem_frac", type=float, default=0.25); ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--final", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--window", type=int, default=8)
ap.add_argument("--val_max", type=int, default=0, help="cap on non-trivial val shots per run during training (0 = all)")
ap.add_argument("--parts", nargs="+", default=["val", "test"], help="with --final: which splits to score (val alone first, to compare models before the single test scoring)")
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
CACHE = f"{OUT}/ibm_match"; os.makedirs(CACHE, exist_ok=True); os.makedirs(f"{OUT}/models", exist_ok=True)


def coords(patch, T):
    c = _ibm_coords(*IBM_PATCHES[patch], T, rotate=True).astype(float)
    c[:, 0] = c[:, 0].max() - c[:, 0]                 # mirror: sectors now match Stim's rotated memory graph
    return c


def match_cached(key, mf, D):
    f = f"{CACHE}/{key}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["H"], z["pred"]
    H, pred = mf(D); np.savez_compressed(f, H=H.astype(np.uint8), pred=pred); return H, pred


data = {}
for patch in a.patches:
    for T in a.rounds:
        root = f"{paths.IBM_BERLIN}/{patch}/T{T}"
        dem = stim.DetectorErrorModel.from_file(f"{root}/error_model.dem"); nd = dem.num_detectors
        dets = stim.read_shot_data_file(path=f"{root}/detection_events.b8", format="b8", num_measurements=nd).astype(bool)
        obs = stim.read_shot_data_file(path=f"{root}/logical_flips.b8", format="b8", num_measurements=1)[:, 0].astype(bool)
        nt, tv = np.nonzero(dets.any(1))[0], np.nonzero(~dets.any(1))[0]
        part = {p: (nt[split_indices(len(nt), p)], tv[split_indices(len(tv), p)]) for p in ("train", "val", "test")}
        g = CodeGraph(dem, coords(patch, T)); mf = MatchFeatures(dem)
        x = dict(dets=dets, obs=obs, part=part, g=g, gt=g.tensors(), mf=mf, sampler=dem.compile_sampler(seed=a.seed * 100 + T))
        ev = {}
        for p in a.parts if a.final else ("val",):
            ix = part[p][0]; ev[p] = (ix, match_cached(f"{patch}_T{T}_{p}", mf, dets[ix]))
        x["ev"] = ev; data[patch, T] = x
        print(f"loaded {patch} T{T}: {nd} detectors, {len(part['train'][0])} non-trivial train shots", flush=True)
KEYS = list(data)

net = GenNet(a.hidden, a.blocks, 2, a.window, False, True)
if a.init: net.load_state_dict(torch.load(a.init)["state_dict"])
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)


@torch.no_grad()
def evaluate(part, cap=0):
    """Fails over ALL shots of the part (trivial shots count as 'no flip', as in Lange et al.); also MWPM fails."""
    net.eval(); res = {}
    for k, x in data.items():
        ix, (H, pred) = x["ev"][part]; tv = x["part"][part][1]
        if cap: ix, H, pred = ix[:cap], H[:cap], pred[:cap]
        wrong = mw = int(x["obs"][tv].sum()) if not cap else 0
        for s in range(0, len(ix), 512):
            sl = slice(s, s + 512)
            f = x["g"].featurize(x["dets"][ix[sl]], (H[sl].astype(np.float32), pred[sl]))
            lg = net(torch.from_numpy(f), x["gt"]); wrong += int(((lg > 0).numpy() != x["obs"][ix[sl]]).sum())
        mw += int((pred != x["obs"][ix]).sum())
        res[k] = (wrong, mw, len(ix) + (0 if cap else len(tv)))
    net.train(); return res


def fmt(r):
    return " ".join(f"{p[-7:]}T{T}:{w / n:.4f}/{m / n:.4f}" for (p, T), (w, m, n) in r.items())


LAST = f"{OUT}/models/{a.tag}_last.pt"; best, hist, step, t_start = 1e9, [], 0, time.time()
if os.path.exists(LAST):                               # resume after a container restart
    st = torch.load(LAST, weights_only=False); net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"])
    best, hist, step = st["best"], st["hist"], st["step"]; t_start = time.time() - 3600 * st["hours"]
    rng = np.random.default_rng(a.seed + step); print(f"resumed at step {step} ({st['hours']:.2f} h)", flush=True)
elif not a.final:
    r0 = evaluate("val", a.val_max); print("val before (GenNet+M/MWPM)", fmt(r0), flush=True)

while not a.final and time.time() - t_start < 3600 * a.hours:
    frac = (time.time() - t_start) / (3600 * a.hours)
    for gr in opt.param_groups: gr["lr"] = a.lr * min(1, step / 300) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
    k = KEYS[rng.integers(len(KEYS))]; x = data[k]
    if rng.random() < a.dem_frac:
        D, O, _ = x["sampler"].sample(4 * a.bs); keep = D.any(1); D, O = D[keep][:a.bs], O[keep][:a.bs, 0]
    else:
        ix = np.sort(rng.choice(x["part"]["train"][0], a.bs, replace=False)); D, O = x["dets"][ix], x["obs"][ix]
    H, pred = x["mf"](D)
    loss = F.binary_cross_entropy_with_logits(net(torch.from_numpy(x["g"].featurize(D, (H, pred))), x["gt"]),
                                              torch.from_numpy(O.astype(np.float32)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    if step % a.eval_every == 0:
        r = evaluate("val", a.val_max); score = float(np.mean([w / n for w, m, n in r.values()]))
        hist.append(dict(step=step, hours=(time.time() - t_start) / 3600, val={f"{p} T{T}": w / n for (p, T), (w, m, n) in r.items()}))
        print(f"step {step} ({(time.time() - t_start) / 60:.0f} min) mean {score:.4f} " + fmt(r), flush=True)
        if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
        torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), best=best, hist=hist, step=step,
                        hours=(time.time() - t_start) / 3600), LAST)
        json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)

if a.final:
    net.load_state_dict(torch.load(f"{OUT}/models/{a.tag}.pt")["state_dict"])
    for part in a.parts:
        r = evaluate(part); out = []
        for (p, T), (w, m, n) in r.items():
            ship = {q["decoder"]: q for q in json.load(open(f"{paths.GNNRNN_REPO}/results/ibm_{p}.json")) if q["rounds"] == T}
            out.append(dict(patch=p, rounds=T, shots=n, gennet_m=w / n, gennet_m_ci=wilson(w, n), mwpm=m / n, mwpm_ci=wilson(m, n),
                            gnnrnn=ship["nn"]["p_L"], gnnrnn_mwpm=ship["mwpm"]["p_L"], gnnrnn_shots=ship["nn"]["shots"]))
            print(f"{part.upper()} {p} T{T}: GenNet+M {w / n:.4f}  MWPM {m / n:.4f}  | Lange: GNN-RNN {ship['nn']['p_L']:.4f} "
                  f"MWPM {ship['mwpm']['p_L']:.4f}  on {n} ({ship['nn']['shots']})", flush=True)
        json.dump(out, open(f"{OUT}/models/{a.tag}_{part}.json", "w"), indent=1)
