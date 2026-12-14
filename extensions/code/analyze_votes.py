"""analyze_votes.py: what the per-round votes of the vote network look like (paper Section 6.5 and fig_votes.png).

Reading r of the product is wrong when e_r = y xor q_r = 1 (y = the label "first reading wrong", q_r = running parity).
A vote v_r supports "first reading wrong" when it has the sign of (2 q_r - 1), so the signed weight of round r is
w_r = v_r (2 q_r - 1). The network is bidirectional, so the SIGN of a vote can carry the decision itself and says
little. The SIZE |v_r| does not have this problem: it shows how much the network lets a round count.
Hardware: |v_r| against the truth of the reading. Simulation: |v_r| against the true leakage record.
usage: python analyze_votes.py   (hardware run T100, model v1; simulation run T50_pL0.005, model sim_s)
"""
import os, json, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common
from common import REPO, load_run, part_indices, T_of
from votenet import VoteNet, featurize
import streamnet

M = f"{REPO}/extensions/models"; out = {}


def auc(score, pos):
    """Probability that a random positive has a larger score than a random negative."""
    r = np.argsort(np.argsort(score)) + 1.0; n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---- hardware: vote network on T = 100, validation and test shots (the network never trained on them)
run = "T100"; T = T_of(run); dets, obs, _ = load_run(run)
sel = np.sort(np.concatenate([part_indices(dets, "val"), part_indices(dets, "test")]))
ck = torch.load(f"{M}/v1.pt"); net = VoteNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.eval()
V, Q, Y = [], [], []
with torch.no_grad():
    for j in range(0, len(sel), 1000):
        i = sel[j:j + 1000]; f, ql = featurize(dets[i], run, ck["variant"]); x = torch.from_numpy(f)
        if net.n_cond: x = torch.cat([x, torch.zeros(len(f), x.shape[1], net.n_cond)], 2)
        h, _ = net.rnn(net.inp(x)); V.append(net.vote(h)[:, :, 0].numpy())
        q = (f[:, :, 22] < 0); Q.append(q); Y.append(obs[i] ^ ql)                      # channel 22 = q_r as +-1
V, Q, Y = np.concatenate(V), np.concatenate(Q), np.concatenate(Y)
R = np.arange(1, T)                                                                   # rounds with a reading that differs from round 0
w = (V * (2.0 * Q - 1))[:, R]; e = (Y[:, None] ^ Q)[:, R]                             # weight and truth "reading r is wrong"
p_r = e.mean(0); ideal = np.log((1 - p_r) / p_r); a = np.abs(V[:, R])
hw = dict(run=run, shots=len(sel), rounds=R.tolist(), p_wrong=p_r.tolist(), ideal=ideal.tolist(), w_mean=w.mean(0).tolist(),
          w_right=[float(w[~e[:, k], k].mean()) for k in range(len(R))], w_wrong=[float(w[e[:, k], k].mean()) for k in range(len(R))],
          size_right=[float(a[~e[:, k], k].mean()) for k in range(len(R))], size_wrong=[float(a[e[:, k], k].mean()) for k in range(len(R))],
          size_mean_right=float(a[~e].mean()), size_mean_wrong=float(a[e].mean()), share_wrong=float(e.mean()),
          auc_size_detects_right_reading=auc(a.ravel(), ~e.ravel()),
          auc_round_index_only=auc(np.broadcast_to(ideal, w.shape).ravel(), ~e.ravel()))
out["hardware"] = hw
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in hw.items() if not isinstance(v, list)})


# ---- simulation: StreamNet product stream on T = 50, p_L = 5e-3, against the true leakage record
sim = f"{REPO}/data/sim_stab"; srun = "T50_pL0.005"
if os.path.isdir(f"{sim}/{srun}"):
    common.STAB = sim; Ts = T_of(srun); dets, obs, _ = load_run(srun)
    shp = np.load(f"{sim}/{srun}/leak_shape.npy"); leak = np.unpackbits(np.load(f"{sim}/{srun}/leak.npy"))[:np.prod(shp)].reshape(shp).astype(bool)
    sel = part_indices(dets, "test"); ck = torch.load(f"{M}/sim_s.pt"); net = streamnet.StreamNet(**ck["cfg"]); net.load_state_dict(ck["state_dict"]); net.eval()
    V, Q, Y = [], [], []
    with torch.no_grad():
        for j in range(0, len(sel), 500):
            i = sel[j:j + 500]; f, ql = streamnet.featurize(dets[i], srun, 0.0)
            V.append(net.votes(torch.from_numpy(f))[:, 8].numpy()); Q.append(f[:, 8, :, 2] < 0); Y.append(obs[i] ^ ql)
    V, Q, Y = np.concatenate(V), np.concatenate(Q), np.concatenate(Y); R = np.arange(1, Ts)
    a = np.abs(V[:, R]); e = (Y[:, None] ^ Q)[:, R]; nl = leak[sel].sum(1)[:, R]                    # leaked data qubits in round r
    s = dict(run=srun, shots=len(sel))
    for name, m in [("no qubit leaked", nl == 0), ("one leaked", nl == 1), ("two or more leaked", nl >= 2)]:
        s[name] = dict(share=float(m.mean()), size_mean=float(a[m].mean()), size_median=float(np.median(a[m])), p_wrong=float(e[m].mean()))
    s["auc_size_detects_no_leak"] = auc(a.ravel(), (nl == 0).ravel())
    out["simulation"] = s; print(s)
json.dump(out, open(f"{REPO}/extensions/results/votes.json", "w"), indent=1)

# ---- figure
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), dpi=200, gridspec_kw=dict(width_ratios=[1.6, 1]))
ax[0].plot(hw["rounds"], hw["size_right"], color="#257de0", lw=1.6, label="reading is right")
ax[0].plot(hw["rounds"], hw["size_wrong"], color="#f47230", lw=1.6, ls="--", label="reading is wrong")
ax[0].set_xlabel("round r"); ax[0].set_ylabel("mean size of the vote |v_r|"); ax[0].set_title("hardware, T = 100, vote network", loc="left", fontsize=9, color=INK)
ax[0].legend(frameon=False); ax[0].grid(axis="y", color=GRID, lw=0.8); ax[0].set_axisbelow(True); ax[0].set_ylim(0)
if "simulation" in out:
    names = ["no qubit leaked", "one leaked", "two or more leaked"]; vals = [out["simulation"][n]["size_mean"] for n in names]
    b = ax[1].bar(["none", "one", "two or more"], vals, color="#257de0", width=0.55)
    for r_, v_ in zip(b, vals): ax[1].text(r_.get_x() + r_.get_width() / 2, v_ + 0.015, f"{v_:.2f}", ha="center", color=INK, fontsize=9)
    ax[1].set_ylabel("mean size of the vote |v_r|"); ax[1].set_xlabel("data qubits leaked in the round"); ax[1].set_title("simulation, T = 50, StreamNet", loc="left", fontsize=9, color=INK)
    ax[1].grid(axis="y", color=GRID, lw=0.8); ax[1].set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{REPO}/extensions/paper/fig_votes.png"); print("saved")
