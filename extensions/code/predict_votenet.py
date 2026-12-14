"""predict_votenet.py: per-shot logits of trained VoteNet checkpoints on every shot of every run.
Several checkpoints are averaged in logit space (seed ensemble). Saves <EXT_OUT>/<run>/<name>_logit.npy.
usage: python predict_votenet.py --name vote_v1 --ckpt v1 [v1b ...] [--runs ...]"""
import os, argparse, numpy as np, torch
from common import RUNS, OUT, REPO, load_run, T_of, alpha_of, part_indices
from votenet import VoteNet, featurize
import streamnet

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--runs", nargs="*", default=RUNS); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--all", type=int, default=0)   # 1: also the train shots (default: val and test only, the rest NaN)
a = ap.parse_args(); torch.set_num_threads(a.threads)
nets = []
for c in a.ckpt:
    f = f"{OUT}/models/{c}.pt"
    ck = torch.load(f if os.path.exists(f) else f"{REPO}/extensions/models/{c}.pt")   # released checkpoints
    net = streamnet.StreamNet(**ck["cfg"]) if ck.get("model") == "stream" else VoteNet(**ck["cfg"])
    net.load_state_dict(ck["state_dict"]); net.eval(); nets.append((net, ck))
for run in a.runs:
    dets, obs, _ = load_run(run); N = len(dets); out = np.full(N, np.nan, np.float32); bs = max(512, 100000 // T_of(run))
    sel = np.arange(N) if a.all else np.sort(np.concatenate([part_indices(dets, "val"), part_indices(dets, "test")]))
    with torch.no_grad():
        for j in range(0, len(sel), bs):
            i = sel[j:j + bs]; acc = 0
            for net, ck in nets:
                if ck.get("model") == "stream":
                    f, ql = streamnet.featurize(dets[i], run, alpha_of(run) if ck.get("cond", 1) else 0.0)
                    acc = acc + net(torch.from_numpy(f)).numpy()
                else:
                    f, ql = featurize(dets[i], run, ck["variant"])
                    cond = torch.full((len(f), 1), alpha_of(run)) if net.n_cond else None
                    acc = acc + net(torch.from_numpy(f), cond).numpy()
            out[i] = (acc / len(nets)) * np.where(ql, -1, 1)
    os.makedirs(f"{OUT}/{run}", exist_ok=True); np.save(f"{OUT}/{run}/{a.name}_logit.npy", out); print(run, "done", flush=True)
