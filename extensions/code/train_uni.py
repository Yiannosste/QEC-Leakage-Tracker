"""train_uni.py: train ONE UniNet on all ibm_berlin runs at once: the 17 stability runs and the 15 memory runs.

Splits: Lange et al.'s (seed 42, 80/10/10, trivial and non-trivial shots split apart) for every run, so the shots are
the same ones every other decoder in this study was scored on. Each step picks one run and draws a batch of real
training shots, or (with probability --dem_frac) shots sampled from that run's calibrated error model.
Selection: the checkpoint with the lowest mean over runs of (UniNet failures / MWPM failures) on validation.
--final 1 scores the given --parts once and writes per-run results.
usage: python train_uni.py --tag uni1 --hours 6 [--init ../models/gmi2.pt] [--final 1 --parts val]
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn.functional as F, stim
from common import OUT, paths, split_indices, wilson, RUNS, load_run, alpha_of
from gennet import CodeGraph, MatchFeatures
from uninet import UniNet, featurize
from gnnrnn.data import IBM_PATCHES, _ibm_coords

MEM = ["memory_d3_q36", "memory_d3_q85", "memory_d5_q85"]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--init", default="")
ap.add_argument("--hours", type=float, default=6.0); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--dem_frac", type=float, default=0.25); ap.add_argument("--eval_every", type=int, default=1000)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--final", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--window", type=int, default=8)
ap.add_argument("--val_max", type=int, default=1500); ap.add_argument("--stab_w", type=float, default=0.5, help="probability a step uses a stability run")
ap.add_argument("--parts", nargs="+", default=["val"]); ap.add_argument("--ckpt", default="")
ap.add_argument("--distill", type=float, nargs=2, default=[0, 0], help="weight of the teacher loss at start and end (0 0 = off)")
ap.add_argument("--teachers", nargs="+", default=["v1", "s1"], help="stability teachers (logits averaged); memory teacher = --mem_teacher")
ap.add_argument("--device", default="cpu")
ap.add_argument("--residual", type=int, default=0)
ap.add_argument("--skip_mem", type=int, default=0)
ap.add_argument("--mem_teacher", default="../models/gmi2.pt")
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
DEV = torch.device(a.device)
TN = lambda arr: torch.from_numpy(np.ascontiguousarray(arr)).to(DEV)
CACHE = f"{OUT}/uni_match"; os.makedirs(CACHE, exist_ok=True); os.makedirs(f"{OUT}/models", exist_ok=True)


def coords(patch, T):
    c = _ibm_coords(*IBM_PATCHES[patch], T, rotate=True).astype(float)
    c[:, 0] = c[:, 0].max() - c[:, 0]                 # mirror: sectors match Stim's rotated memory graph
    return c


def match_cached(key, mf, D):
    f = f"{CACHE}/{key}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["H"].astype(np.float32), z["pred"]
    H, pred = mf(D); np.savez_compressed(f, H=H.astype(np.uint8), pred=pred); return H, pred


def add(key, dets, obs, dem, c, alpha):
    nt, tv = np.nonzero(dets.any(1))[0], np.nonzero(~dets.any(1))[0]
    part = {p: (nt[split_indices(len(nt), p)], tv[split_indices(len(tv), p)]) for p in ("train", "val", "test")}
    g = CodeGraph(dem, c); mf = MatchFeatures(dem)
    x = dict(dets=dets, obs=obs, part=part, g=g, gt={kk: vv.to(DEV) for kk, vv in g.tensors().items()}, mf=mf, alpha=alpha,
             sampler=dem.compile_sampler(seed=a.seed * 1000 + len(data)))
    x["ev"] = {p: (part[p][0], match_cached(f"{key[0]}_{key[1]}_{p}", mf, dets[part[p][0]]))
               for p in (a.parts if a.final else ("val",))}
    data[key] = x
    print(f"loaded {key}: {dem.num_detectors} detectors, {len(part['train'][0])} non-trivial train shots", flush=True)


data = {}
for run in RUNS:
    dets, obs, dem = load_run(run); add(("stability_d3", run), dets, obs, dem, coords("stability_d3", int(run.split("_")[0][1:])), alpha_of(run))
for patch in ([] if a.skip_mem else MEM):
    for T in [5, 10, 20, 30, 50]:
        root = f"{paths.IBM_BERLIN}/{patch}/T{T}"
        dem = stim.DetectorErrorModel.from_file(f"{root}/error_model.dem"); nd = dem.num_detectors
        dets = stim.read_shot_data_file(path=f"{root}/detection_events.b8", format="b8", num_measurements=nd).astype(bool)
        obs = stim.read_shot_data_file(path=f"{root}/logical_flips.b8", format="b8", num_measurements=1)[:, 0].astype(bool)
        add((patch, f"T{T}"), dets, obs, dem, coords(patch, T), 0.0)
SK = [k for k in data if k[0] == "stability_d3"]; MK = [k for k in data if k[0] != "stability_d3"] or SK

net = UniNet(a.hidden, a.blocks, 2, a.window, bool(a.residual))
if a.init:
    st0 = torch.load(a.init, weights_only=False, map_location="cpu")
    if "residual" in st0.get("cfg", {}): net.load_state_dict(st0["state_dict"])   # a UniNet checkpoint
    else: net.load_gennet(st0["state_dict"])                                     # a GenNet+M checkpoint
net.to(DEV)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

# teachers (distillation): the stability specialists (VoteNet v1, StreamNet s1) and the memory GenNet+M gmi2.
# All were trained on train shots only, so their logits on train shots are fair soft targets.
TS, TM = [], None
if a.distill[0] > 0:
    import streamnet, votenet
    from gennet import GenNet
    from common import REPO
    for c in a.teachers:
        ck = torch.load(f"{REPO}/extensions/models/{c}.pt", weights_only=False, map_location="cpu")
        tn = streamnet.StreamNet(**ck["cfg"]) if ck.get("model") == "stream" else votenet.VoteNet(**ck["cfg"])
        tn.load_state_dict(ck["state_dict"]); tn.to(DEV).eval(); TS.append((tn, ck))
    ck = torch.load(a.mem_teacher, weights_only=False, map_location="cpu"); TM = GenNet(**ck["cfg"]); TM.load_state_dict(ck["state_dict"]); TM.to(DEV).eval()


@torch.no_grad()
def teacher_logit(k, D, f):
    if k[0] != "stability_d3": return TM(TN(f[..., :9]), data[k]["gt"])
    run, acc = k[1], 0
    for tn, ck in TS:
        if ck.get("model") == "stream":
            ft, ql = streamnet.featurize(D, run, alpha_of(run) if ck.get("cond", 1) else 0.0); acc = acc + tn(TN(ft))
        else:
            ft, ql = votenet.featurize(D, run, ck["variant"])
            cond = torch.full((len(ft), 1), alpha_of(run), device=DEV) if tn.n_cond else None
            acc = acc + tn(TN(ft), cond)
    return (acc / len(TS)) * TN(np.where(ql, -1.0, 1.0).astype(np.float32))


@torch.no_grad()
def evaluate(part, cap=0, keep_logits=False):
    """Fails over ALL shots of the part (trivial shots count as 'no flip'); also MWPM fails. With cap: first cap
    non-trivial shots only."""
    net.eval(); res, logits = {}, {}
    for k, x in data.items():
        ix, (H, pred) = x["ev"][part]; tv = x["part"][part][1]
        if cap: ix, H, pred = ix[:cap], H[:cap], pred[:cap]
        wrong = mw = int(x["obs"][tv].sum()) if not cap else 0
        L = []
        for s in range(0, len(ix), 256):
            sl = slice(s, s + 256)
            f = featurize(x["g"], x["dets"][ix[sl]], (H[sl].astype(np.float32), pred[sl]), x["alpha"])
            lg = net(TN(f), x["gt"]).cpu().numpy(); L.append(lg); wrong += int(((lg > 0) != x["obs"][ix[sl]]).sum())
        mw += int((pred != x["obs"][ix]).sum())
        res[k] = (wrong, mw, len(ix) + (0 if cap else len(tv)))
        if keep_logits: logits[k] = (ix, np.concatenate(L))
    net.train(); return (res, logits) if keep_logits else res


def summary(r):
    sw = sum(r[k][0] for k in SK); sm = sum(r[k][1] for k in SK); mw = sum(r[k][0] for k in MK); mm = sum(r[k][1] for k in MK)
    score = float(np.mean([w / max(m, 1) for w, m, n in r.values()]))
    return score, f"score {score:.4f} | stability {sw} (MWPM {sm}) | memory {mw} (MWPM {mm})"


LAST = f"{OUT}/models/{a.tag}_last.pt"; best, hist, step, t_start = 1e9, [], 0, time.time()
if os.path.exists(LAST) and not a.final:
    st = torch.load(LAST, weights_only=False, map_location="cpu"); net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"])
    best, hist, step = st["best"], st["hist"], st["step"]; t_start = time.time() - 3600 * st["hours"]
    rng = np.random.default_rng(a.seed + step); print(f"resumed at step {step} ({st['hours']:.2f} h)", flush=True)
elif not a.final:
    print("val before:", summary(evaluate("val", a.val_max))[1], flush=True)

while not a.final and time.time() - t_start < 3600 * a.hours:
    frac = (time.time() - t_start) / (3600 * a.hours)
    for gr in opt.param_groups: gr["lr"] = a.lr * min(1, step / 300) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
    keys = SK if rng.random() < a.stab_w else MK
    k = keys[rng.integers(len(keys))]; x = data[k]
    if rng.random() < a.dem_frac:
        D, O, _ = x["sampler"].sample(4 * a.bs); keep = D.any(1); D, O = D[keep][:a.bs], O[keep][:a.bs, 0]
    else:
        ix = np.sort(rng.choice(x["part"]["train"][0], a.bs, replace=False)); D, O = x["dets"][ix], x["obs"][ix]
    H, pred = x["mf"](D)
    fe = featurize(x["g"], D, (H, pred), x["alpha"]); lg = net(TN(fe), x["gt"])
    loss = F.binary_cross_entropy_with_logits(lg, TN(O.astype(np.float32)))
    lam = a.distill[0] + (a.distill[1] - a.distill[0]) * frac
    if lam > 0: loss = loss + lam * F.binary_cross_entropy_with_logits(lg, torch.sigmoid(teacher_logit(k, D, fe)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    if step % a.eval_every == 0:
        r = evaluate("val", a.val_max); score, txt = summary(r)
        hist.append(dict(step=step, hours=(time.time() - t_start) / 3600, score=score, val={f"{p} {T}": w / n for (p, T), (w, m, n) in r.items()}))
        print(f"step {step} ({(time.time() - t_start) / 60:.0f} min) {txt}", flush=True)
        if score < best: best = score; torch.save(dict(cfg=net.cfg, state_dict=net.state_dict(), args=vars(a), step=step), f"{OUT}/models/{a.tag}.pt")
        torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), best=best, hist=hist, step=step,
                        hours=(time.time() - t_start) / 3600), LAST)
        json.dump(hist, open(f"{OUT}/models/{a.tag}_hist.json", "w"), indent=1)

if a.final:
    ck = torch.load(a.ckpt or f"{OUT}/models/{a.tag}.pt", weights_only=False, map_location="cpu"); net = UniNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.to(DEV)
    for part in a.parts:
        r, lg = evaluate(part, keep_logits=True); print(part.upper(), summary(r)[1], flush=True)
        out = []
        for (p, T), (w, m, n) in r.items():
            out.append(dict(patch=p, run=T, shots=n, uni=w / n, uni_fails=w, uni_ci=wilson(w, n), mwpm=m / n, mwpm_fails=m))
            print(f"{part.upper()} {p} {T}: UniNet {w / n:.4f}  MWPM {m / n:.4f}  ({n} shots)", flush=True)
            if p == "stability_d3":           # full-length logits (file order) for the stability benchmark and stacking
                ix, L = lg[p, T]; full = f"{OUT}/{T}/uni_{a.tag}_logit.npy"; os.makedirs(os.path.dirname(full), exist_ok=True)
                arr = np.load(full) if os.path.exists(full) else np.full(len(data[p, T]["obs"]), -30.0, np.float32)
                arr[ix] = L; np.save(full, arr)
        json.dump(out, open(f"{OUT}/models/{a.tag}_{part}.json", "w"), indent=1)
