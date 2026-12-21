"""Plot training curves (batch accuracy and loss vs. step) from a train.py log.

    python plot_curves.py bench_assoc_long.log --models resonance_slow,transformer --out assoc_curves.png
"""
import argparse
import re

import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # fixed categorical order
LABELS = {"resonance_slow": "Resonance (slow waves)", "transformer": "Transformer",
          "resonance": "Resonance (fast waves)", "wave_linear": "Wave field (linear)"}


def parse(path):
    runs, cur = {}, None
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"\[(\w+)\] (\w+):", line)
        if m:
            cur = runs.setdefault(m.group(2), {"step": [], "loss": [], "acc": [], "eval": None})
            continue
        m = re.search(r"step\s+(\d+)\s+loss ([\d.]+)\s+batch acc ([\d.]+)", line)
        if m and cur is not None:
            cur["step"].append(int(m.group(1)))
            cur["loss"].append(float(m.group(2)))
            cur["acc"].append(float(m.group(3)) * 100)
        m = re.search(r"eval acc ([\d.]+)", line)
        if m and cur is not None:
            cur["eval"] = float(m.group(1)) * 100
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--models", default="resonance_slow,transformer")
    p.add_argument("--title", default="Associative recall: accuracy and loss vs. training step")
    p.add_argument("--out", default="curves.png")
    a = p.parse_args()
    runs = parse(a.log)
    models = [m for m in a.models.split(",") if m in runs]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Training step")

    ax_acc, ax_loss = axes
    for i, m in enumerate(models):
        r, c = runs[m], SERIES[i]
        lab = LABELS.get(m, m)
        for ax, ys in ((ax_acc, r["acc"]), (ax_loss, r["loss"])):
            ax.plot(r["step"], ys, color=c, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=lab)
        if r["eval"] is not None:                                    # direct label at the end
            ax_acc.annotate(f"{lab}: {r['eval']:.1f}% held-out", (r["step"][-1], r["acc"][-1]),
                            xytext=(-8, -16 - 14 * i), textcoords="offset points",
                            ha="right", color=INK, fontsize=9)

    ax_acc.set_title("Batch accuracy (%)", loc="left", color=INK, fontsize=11)
    ax_acc.set_ylim(0, 105)
    ax_acc.axhline(100 / 64, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax_acc.text(ax_acc.get_xlim()[1], 100 / 64 + 2, "chance 1.6%", ha="right", color=MUTED, fontsize=8)

    ax_loss.set_title("Training loss (log scale)", loc="left", color=INK, fontsize=11)
    ax_loss.set_yscale("log")

    handles, labels = ax_acc.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(models), frameon=False)
    fig.suptitle(a.title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Accuracy is measured on the current training batch every 500 steps; "
             "held-out accuracy is on 8,192 unseen queries after step 5000.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
