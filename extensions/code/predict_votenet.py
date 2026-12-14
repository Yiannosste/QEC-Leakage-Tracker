"""predict_votenet.py: per-shot logits of trained VoteNet checkpoints on every shot of every run.
Several checkpoints are averaged in logit space (seed ensemble). Saves <EXT_OUT>/<run>/<name>_logit.npy.
usage: python predict_votenet.py --name vote_v1 --ckpt v1 [v1b ...] [--runs ...]"""
import os, argparse, numpy as np, torch
from common import RUNS, OUT, load_run, T_of, alpha_of
from votenet import VoteNet, featurize
import streamnet

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--runs", nargs="*", default=RUNS); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args(); torch.set_num_threads(a.threads)
nets = []
for c in a.ckpt:
    ck = torch.load(f"{OUT}/models/{c}.pt")
    net = streamnet.StreamNet(**ck["cfg"]) if ck.get("model") == "stream" else VoteNet(**ck["cfg"])
    net.load_state_dict(ck["state_dict"]); net.eval(); nets.append((net, ck))
for run in a.runs:
    dets, obs, _ = load_run(run); N = len(dets); out = np.zeros(N, np.float32); bs = max(512, 100000 // T_of(run))
    with torch.no_grad():
        for i in range(0, N, bs):
            acc = 0
            for net, ck in nets:
                if ck.get("model") == "stream":
                    f, ql = streamnet.featurize(dets[i:i + bs], run, alpha_of(run) if ck.get("cond", 1) else 0.0)
                    acc = acc + net(torch.from_numpy(f)).numpy()
                else:
                    f, ql = featurize(dets[i:i + bs], run, ck["variant"])
                    cond = torch.full((len(f), 1), alpha_of(run)) if net.n_cond else None
                    acc = acc + net(torch.from_numpy(f), cond).numpy()
            out[i:i + bs] = (acc / len(nets)) * np.where(ql, -1, 1)
    os.makedirs(f"{OUT}/{run}", exist_ok=True); np.save(f"{OUT}/{run}/{a.name}_logit.npy", out); print(run, "done", flush=True)
