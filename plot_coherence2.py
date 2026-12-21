"""Coherence figure for the ICML draft: accuracy vs fixed wave speed c (16-pair MQAR, lag task) with the
equal-energy reference curve of Thm 3.2.

    python plot_coherence2.py   # -> paper/figs/coherence.pdf
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 (venue font rules)
import matplotlib.pyplot as plt

import coherence_theory as ct

R = "gpu_results"


def acc(pattern):
    out = {}
    for f in glob.glob(os.path.join(R, pattern)):
        d = json.load(open(f))
        c = float(d["model"].split("_c")[1].split("_")[0])
        out.setdefault(c, []).append(100 * d["eval_acc"])
    cs = sorted(out)
    return np.array(cs), np.array([np.mean(out[c]) for c in cs]), np.array([np.min(out[c]) for c in cs])


def reference(cs, K=8, harmonic=True):
    lags = ct.assoc_lags()
    f, w = ct.features(K, harmonic)
    phis = np.linspace(0, 2 * np.pi, 361)
    vals = []
    for c in cs:
        r = np.exp(1j * c * np.outer(lags, f)) @ w
        vals.append(max(np.mean(np.real(np.exp(-1j * p) * r)) for p in phis))
    return np.array(vals)


def main():
    series = [
        ("free clock, 2k steps", "assoc_resonance_h2_k8_c*_robust_cv2_L16_lr0.001_st2000_s*.json", "#9aa5b1", "o", "--"),
        ("free clock, 6k steps", "assoc_resonance_h2_k8_c*_robust_cv2_L16_lr0.001_st6000_s[0-2].json", "#4a6fa5", "o", "-"),
        ("frozen clock, 6k steps", "assoc_resonance_fixed_h2_k8_c*_robust_cv2_L16_lr0.001_st6000_s[0-2].json", "#c0504d", "s", "-"),
        ("lag task (position), 2k", "lag_resonance_k8_c*_L16_lr0.001_st2000_s*.json", "#6a9f58", "^", ":"),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for lab, pat, col, mk, ls in series:
        cs, m, lo = acc(pat)
        if len(cs):
            ax.plot(cs, m, ls, color=col, marker=mk, ms=3.5, lw=1.2, label=lab)
    grid = np.logspace(np.log10(0.004), np.log10(0.25), 120)
    ax.plot(grid, 100 * reference(grid), color="black", lw=0.8, alpha=0.6, label="equal-energy coherence (x100)")
    ax.axvline(0.015, color="black", lw=0.6, ls=":", alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("fixed wave speed $c$ (rad/step per mode index)", fontsize=8)
    ax.set_ylabel("test accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, 103)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    ax.set_title("(a) accuracy, 16-pair MQAR", fontsize=8)
    # (b) retrieval-head 90% energy bandwidth x max lag (measure_dt.py on ckpt_dt/, seed 0, 2026-12-12)
    free_c, free_v = [0.005, 0.03, 0.07], [0.17, 0.20, 0.30]
    froz_c, froz_v = [0.005, 0.02, 0.05, 0.1], [1.95, 7.80, 13.65, 19.50]
    bx.plot(free_c, free_v, "-o", color="#4a6fa5", ms=3.5, lw=1.2, label="free clock")
    bx.plot(froz_c, froz_v, "-s", color="#c0504d", ms=3.5, lw=1.2, label="frozen clock")
    bx.axhline(np.pi, color="black", lw=0.7, ls="--", alpha=0.7)
    bx.text(0.0055, np.pi * 1.15, r"$\pi$ (Thm. 3.2a)", fontsize=6.5)
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xlabel("fixed wave speed $c$", fontsize=8)
    bx.set_ylabel(r"$B_{90}\cdot L_{\max}$ (retrieval head)", fontsize=8)
    bx.tick_params(labelsize=7)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    bx.legend(fontsize=6, frameon=False, loc="center right")
    bx.set_title("(b) where the key energy sits", fontsize=8)
    fig.tight_layout()
    fig.savefig("paper/figs/coherence.pdf", bbox_inches="tight")
    print("saved paper/figs/coherence.pdf")


if __name__ == "__main__":
    main()
