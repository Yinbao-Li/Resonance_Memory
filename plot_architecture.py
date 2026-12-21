"""Architecture diagram of ResoMemo (resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer).

Left: the stack with the cross-layer skip (block i also receives s_i times the input of block i-2, s_i = 0 at init).
Right: one ResoMemo block (gated unit-norm complex writes, harmonic features, dispersive propagator, resonance
readout, per-head D skip, GroupNorm, output gate, MLP).

    python plot_architecture.py            # -> paper/figs/architecture.pdf and .png
"""
import argparse

import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 (venue font rules)
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

SURFACE, INK, MUTED, LINE = "#ffffff", "#0b0b0b", "#52514e", "#8a8984"
NEUTRAL = ("#f1f0ec", "#b8b6b0")
WAVE = ("#e3eefb", "#2a78d6")
KEY = ("#c9ddf6", "#2a78d6")
SKIP = ("#fbeee0", "#d9822b")


def box(ax, x, y, w, h, text, kind=NEUTRAL, size=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=kind[0], edgecolor=kind[1], linewidth=1.2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, zorder=4,
            linespacing=1.45, fontweight=weight)


def path(ax, pts, arrow=True, color=LINE, lw=1.1, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=2, solid_capstyle="round", linestyle=ls)
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=color,
                                    linewidth=lw, shrinkA=0, shrinkB=0))


def node(ax, x, y, sym, r=1.6):
    ax.add_patch(Circle((x, y), r, facecolor=SURFACE, edgecolor=LINE, linewidth=1.1, zorder=3))
    ax.text(x, y - 0.1, sym, ha="center", va="center", fontsize=11, color=INK, zorder=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="paper/figs/architecture.png")
    a = p.parse_args()

    fig, ax = plt.subplots(figsize=(14, 9.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 140)
    ax.set_ylim(-5.5, 92)
    ax.axis("off")

    # ---- left: the stack with cross-layer skips --------------------------------------------
    ax.text(2, 88, "ResoMemo", fontsize=12, color=INK, fontweight="bold")
    ax.text(15, 83, r"tokens $x_1,\dots,x_T$", ha="center", fontsize=9.5, color=MUTED)
    box(ax, 15, 77, 18, 4.5, "Embedding")
    path(ax, [(15, 81.5), (15, 79.25)])
    ys = [68, 58, 48, 38]
    labels = ["block 1", "block 2", "block 3", r"blocks 4 … $n$"]
    path(ax, [(15, 74.75), (15, ys[0] + 2.75)])
    for i, (y, lab) in enumerate(zip(ys, labels)):
        box(ax, 15, y, 18, 5.5, lab, KEY, size=9.5, weight="bold")
        if i + 1 < len(ys):
            path(ax, [(15, y - 2.75), (15, ys[i + 1] + 2.75)])
    # cross-layer skip: input of block i-2 -> output of block i (shown for block 3)
    sx = 3.5
    path(ax, [(15, 72.0), (sx, 72.0), (sx, 43.0), (13.7, 43.0)], color=SKIP[1], lw=1.3)
    node(ax, 15, 43.0, "+", r=1.3)
    ax.text(sx - 0.6, 58, r"$s_i\,x^{(i-2)}$", rotation=90, ha="right", va="center", fontsize=8.5,
            color=SKIP[1])
    box(ax, 15, 29, 18, 4.5, "LayerNorm")
    box(ax, 15, 21.5, 18, 4.5, "Linear → vocab")
    path(ax, [(15, 35.25), (15, 31.25)])
    path(ax, [(15, 26.75), (15, 23.75)])
    ax.text(15, 15.5, "next-token\nprediction", ha="center", va="center", fontsize=9, color=MUTED)
    path(ax, [(15, 19.25), (15, 17.6)])
    ax.text(2, 10.5, "cross-layer skip: block $i$ adds\n$s_i$ × (input of block $i{-}2$),\n"
            "one scalar per layer, $s_i=0$ at init", fontsize=7.8, color=SKIP[1], va="center")
    for y0, y1 in ((60.75, 86), (55.25, 0)):
        ax.plot([24, 34], [y0, y1], color="#c9c8c3", linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    # ---- right: one block -------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((34, 0), 104, 86, boxstyle="round,pad=0,rounding_size=2",
                                facecolor="none", edgecolor="#c9c8c3", linewidth=1,
                                linestyle=(0, (3, 3)), zorder=1))
    ax.text(36, 88, "One ResoMemo block (one of $H$ heads shown)", fontsize=12, color=INK, fontweight="bold")

    ax.text(82, 84, r"input $x$", ha="center", fontsize=9.5, color=MUTED)
    box(ax, 82, 78.5, 18, 4.5, "LayerNorm")
    path(ax, [(82, 82.8), (82, 80.75)])
    path(ax, [(82, 76.25), (82, 75)], arrow=False)
    path(ax, [(45, 75), (124, 75)], arrow=False)
    path(ax, [(45, 75), (45, 65)])
    path(ax, [(82, 75), (82, 73.5)])
    path(ax, [(124, 75), (124, 65)])
    box(ax, 82, 71, 40, 5, "Causal depthwise conv (width 2)")
    path(ax, [(63, 67), (101, 67)], arrow=False)
    path(ax, [(82, 68.5), (82, 67)], arrow=False)
    for x in (63, 82, 101):
        path(ax, [(x, 67), (x, 65)])
    box(ax, 45, 62, 17, 6, "query\n" r"$q = g\,\frac{W_q\tilde{x}}{\|W_q\tilde{x}\|}\in\mathbb{C}^K$")
    box(ax, 63, 62, 17, 6, "key (gated write)\n" r"$k = \sigma(w^\top\! \hat x)\, g\,\frac{W_k \hat x}{\|W_k \hat x\|}$")
    box(ax, 82, 62, 15, 6, "value\n" r"$v = W_v\,\hat x$")
    box(ax, 101, 62, 17, 6, "step size\n" r"$\Delta_t = \mathrm{softplus}(w_\Delta^\top \hat x)$")
    box(ax, 124, 62, 17, 6, "output gate\n" r"$\mathrm{SiLU}(W_o\,\tilde{x})$")

    path(ax, [(45, 59), (45, 55.5)])
    path(ax, [(63, 59), (63, 55.5)])
    box(ax, 54, 52, 32, 7, "Harmonic features\n"
        r"$z \rightarrow [\,z_i,\; \sqrt{2-\delta_{ij}}\,z_i z_j\,]$,  $K\!=\!12 \rightarrow F\!=\!90$", KEY)
    path(ax, [(101, 59), (101, 56)])
    box(ax, 101, 51.5, 28, 9, "Dispersive propagator\n"
        r"$\lambda_{t,m} = e^{\Delta_t(-\alpha + i\,\Omega_m)},\; \Omega_m = c\,m$" "\n"
        r"harmonics rotate at $\Omega_i+\Omega_j$", WAVE)

    path(ax, [(63, 48.5), (63, 45)])
    path(ax, [(82, 59), (82, 45)])
    path(ax, [(101, 47), (101, 45)])
    box(ax, 82, 41, 46, 8, "Resonance memory (complex state, per head)\n"
        r"$h_t = \lambda_t \odot h_{t-1} + v_t \otimes \phi(k_t)$" "\n"
        "exact chunked scan, linear in $T$", WAVE)

    path(ax, [(45, 48.5), (45, 33.5)])
    path(ax, [(65, 37), (65, 33.5)])
    box(ax, 55, 30, 30, 7, "Resonance readout\n" r"$y_t = \mathrm{Re}\,\langle h_t,\, \phi(q_t)\rangle$", WAVE)

    # D skip: value straight to the readout sum
    node(ax, 55, 22.5, "+")
    path(ax, [(55, 26.5), (55, 24.1)])
    path(ax, [(82, 57.5), (117, 57.5)], arrow=False, color=SKIP[1], lw=1.3)
    path(ax, [(117, 57.5), (117, 22.5), (56.6, 22.5)], color=SKIP[1], lw=1.3)
    ax.add_patch(Circle((82, 57.5), 0.45, color=SKIP[1], zorder=4))
    ax.text(100, 24, r"D skip  $D_h\, v_t$  (per head)", fontsize=8.5, color=SKIP[1], ha="center")
    path(ax, [(55, 20.9), (55, 16.5)])
    box(ax, 55, 14, 18, 5, "GroupNorm")
    path(ax, [(64, 14), (78.4, 14)])
    node(ax, 80, 14, "×")
    path(ax, [(124, 59), (124, 19), (80, 19), (80, 15.6)])
    path(ax, [(81.6, 14), (91, 14)])
    box(ax, 98, 14, 14, 5, "Linear")
    path(ax, [(105, 14), (114.4, 14)])
    node(ax, 116, 14, "+")
    path(ax, [(82, 82.5), (134, 82.5), (134, 14), (117.6, 14)])
    ax.text(135, 50, "residual", rotation=90, ha="left", va="center", fontsize=8.5, color=MUTED)
    path(ax, [(116, 12.4), (116, 8.8)])
    box(ax, 96, 5.8, 50, 5.5, "MLP block:  LayerNorm → Linear → GELU → Linear,  + residual")
    path(ax, [(121, 5.8), (136.5, 5.8)])
    ax.text(129, 2.6, "to next block", ha="center", va="center", fontsize=8, color=MUTED)

    for i, (kind, label) in enumerate(((KEY, "harmonic resonance"), (WAVE, "wave memory"),
                                      (SKIP, "skip paths"), (NEUTRAL, "standard layers"))):
        x0 = 40 + i * 24
        ax.add_patch(FancyBboxPatch((x0, -4.2), 3.2, 2, boxstyle="round,pad=0,rounding_size=0.5",
                                    facecolor=kind[0], edgecolor=kind[1], linewidth=1))
        ax.text(x0 + 4.5, -3.2, label, va="center", fontsize=8.2, color=INK)
    ax.text(36.5, 5.5, r"$\tilde{x}$: normalized input" "\n" r"$\hat x$: conv output" "\n"
            r"$g$: learned gain per head", fontsize=7.8, color=MUTED, va="center")

    fig.tight_layout(pad=0.4)
    fig.savefig(a.out, dpi=170, facecolor=SURFACE)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf", facecolor=SURFACE)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
