"""Small multiples: batch accuracy vs. step for each task, from one or more train.py logs.

    python plot_fair.py bench_fair.log bench_fair_assoc32.log --out fair_benchmark.png
"""
import argparse
import re

import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"harmonic": "#2a78d6", "resonance_slow": "#9b9a96", "transformer_abs_conv": "#eb6834",
          "lru_conv": "#1baf7a"}
LABELS = {"harmonic": "Harmonic resonance (ours)", "resonance_slow": "Plain resonance",
          "transformer_abs_conv": "Transformer + conv", "lru_conv": "LRU + conv"}
STYLE = {"resonance_slow": "--"}
ALIAS = {"resonance_slow_h2_k8": "harmonic"}
TITLES = {"assoc": "Associative recall, 16 pairs", "assoc32": "Associative recall, 32 pairs",
          "copy": "Selective copy", "induction": "Induction heads"}


def parse(paths):
    runs = {}
    for path in paths:
        cur = None
        tag = "32" if ("assoc32" in path or "waveopt" in path) else ""
        for line in open(path, encoding="utf-8", errors="ignore"):
            m = re.match(r"\[(\w+)\] (\w+):", line)
            if m:
                model = ALIAS.get(m.group(2), m.group(2))
                cur = runs.setdefault((m.group(1) + tag, model), {"step": [], "acc": [], "eval": None})
                continue
            m = re.search(r"step\s+(\d+)\s+loss [\d.]+\s+batch acc ([\d.]+)", line)
            if m and cur is not None:
                cur["step"].append(int(m.group(1)))
                cur["acc"].append(float(m.group(2)) * 100)
            m = re.search(r"eval acc ([\d.]+)", line)
            if m and cur is not None:
                cur["eval"] = float(m.group(1)) * 100
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default="fair_benchmark.png")
    a = p.parse_args()
    runs = parse(a.logs)
    tasks = [t for t in ("assoc", "assoc32", "copy", "induction") if any(k[0] == t for k in runs)]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.9), facecolor=SURFACE, sharey=True)
    for ax, task in zip(axes, tasks):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Training step")
        ax.set_title(TITLES[task], loc="left", color=INK, fontsize=10.5)
        finals = []
        for model in SERIES:
            r = runs.get((task, model))
            if not r:
                continue
            ax.plot(r["step"], r["acc"], color=SERIES[model], linewidth=2, marker="o", markersize=4,
                    linestyle=STYLE.get(model, "-"), zorder=4 if model == "harmonic" else 2,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=LABELS[model])
            if r["eval"] is not None:
                finals.append(f"{LABELS[model]}: {r['eval']:.1f}%")
        ax.text(0.98, 0.04, "Held-out\n" + "\n".join(finals), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=INK, linespacing=1.4,
                bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.4"))
    axes[0].set_ylabel("Batch accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False)
    fig.suptitle("Fair benchmark: every model has the same short causal convolution",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "Batch accuracy every 250 steps during training; held-out accuracy after step 3000. "
             "~105k-145k parameters per model. Harmonic on 32 pairs uses --wave-opt.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
