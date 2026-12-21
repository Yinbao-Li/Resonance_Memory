"""Probe figure: where the layer-2 retrieval head reads the queried pair from (passing vs failing seed).

For every query at key distance >= 3 we take the readout score S[t, s] (probe_d1.scores) of the strongest
layer-2 head and average |S| at source offsets s - 2i relative to the queried key position 2i.

    python plot_probe.py   # -> paper/figs/probe_offsets.pdf
"""
import torch
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 (venue font rules)
import matplotlib.pyplot as plt

from models import build_model
from probe_d1 import capture, scores
from tasks import TASKS
from train import TEST_SEED, assoc_distances

MODEL = "resonance_slow_h2_k8_robust"
RUNS = [("passing seed (4-token conv)", "probe_ckpt/assoc_resonance_slow_h2_k8_robust_L32_lr0.001_st3000_s1.pt"),
        ("failing seed (4-token conv)", "probe_ckpt/assoc_resonance_slow_h2_k8_robust_L32_lr0.001_st3000_s0.pt")]
OFFS = list(range(-2, 6))


def offsets(ckpt, pairs=32, n=96, device="cpu"):
    fn, vocab, lk = TASKS["assoc"]
    x, y = fn(n, torch.Generator().manual_seed(TEST_SEED), **{lk: pairs})
    model = build_model(MODEL, vocab, d=64, n_layers=2, max_len=x.shape[1]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    x, y = x.to(device), y.to(device)
    _, rec = capture(model, x)
    S = scores(rec[1])                                                   # layer 2: (B, T, T, H)
    n_ctx = 2 * pairs
    keys = x[:, 0:n_ctx:2]
    pair_idx = (keys[:, None, :] == x[:, n_ctx:, None]).float().argmax(-1)
    dist = assoc_distances(x, y)
    bi, qi = (dist >= 3).nonzero(as_tuple=True)
    rows = S[:, n_ctx:][bi, qi]                                          # (N, T, H)
    kp = 2 * pair_idx[bi, qi]
    tq = n_ctx + qi
    prof = []
    for off in OFFS:
        pos = (kp + off).clamp(0, x.shape[1] - 1)
        ok = (pos <= tq) & (kp + off >= 0)
        prof.append(rows[torch.arange(len(bi)), pos][ok].abs().mean(0))  # (H,)
    prof = torch.stack(prof)                                             # (offsets, H)
    h = prof.max(0).values.argmax()                                      # retrieval head
    return (prof[:, h] / prof[:, h].sum()).cpu()


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.1), sharey=True)
    for ax, (title, ck) in zip(axes, RUNS):
        p = offsets(ck)
        ax.bar(OFFS, p, color="#4a6fa5", width=0.7)
        ax.set_xticks(OFFS)
        ax.set_xticklabels([f"{o:+d}" if o else "0" for o in OFFS], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"source offset $s-2i$ (key of queried pair at $2i$)", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("share of |readout|", fontsize=8)
    fig.tight_layout()
    fig.savefig("paper/figs/probe_offsets.pdf", bbox_inches="tight")
    print("saved paper/figs/probe_offsets.pdf")


if __name__ == "__main__":
    main()
