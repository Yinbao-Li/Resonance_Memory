"""Aggregate gpu_results/*.json over seeds: robustness tables and figures.

    python summarize.py                 # prints tables, writes gpu_summary.md and figures to gpu_figs/

Reported per (task, length, model, lr, steps): number of seeds, mean +- std and worst test accuracy,
success rate (test acc >= 0.99), median step at which val acc first reached 0.99, and post-solve loss
spikes. For the 32-pair study the LR is chosen per model on the *validation* set (seeds 0-1), and test
numbers are reported at that LR over all seeds, so no test-set selection happens.
"""
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpu_results")
FIGS = os.path.join(HERE, "gpu_figs")


def load():
    rs = []
    for f in glob.glob(os.path.join(OUT, "*.json")):
        r = json.load(open(f))
        if isinstance(r, dict):
            if r.get("tag") == "hw":
                r["twin_only"] = True                              # rerun of a main run, only for the twin sweep
            elif r.get("tag"):
                r["model"] = f"{r['model']}_{r['tag']}"            # keep tagged variants apart
            rs.append(r)
    return rs


def group(rs):
    g = defaultdict(list)
    for r in rs:
        g[(r["task"], r["length"], r["model"], r["lr"], r["steps"])].append(r)
    return g


def row(runs):
    accs = [r["eval_acc"] for r in runs]
    solve = [r["solve_step"] for r in runs if r["solve_step"] is not None]
    return dict(n=len(runs), mean=st.mean(accs), std=st.pstdev(accs) if len(accs) > 1 else 0.0,
                worst=min(accs), success=sum(a >= 0.99 for a in accs) / len(accs),
                solve=st.median(solve) if solve else None, unsolved=len(runs) - len(solve),
                spikes=sum(r.get("loss_spikes", 0) for r in runs),
                val=st.mean(r["val_acc"] for r in runs), val_loss=st.mean(r["val_loss"] for r in runs),
                seeds=sorted(r["seed"] for r in runs))


def fmt_table(rows, title):
    lines = [f"### {title}", "",
             "| task | len | model | lr | steps | seeds | test acc mean ± std | worst | success | median solve step | spikes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in rows:
        task, L, m, lr, steps = key
        solve = "-" if s["solve"] is None else f"{s['solve']:.0f}" + (f" ({s['unsolved']} never)" if s["unsolved"] else "")
        lines.append(f"| {task} | {L} | {m} | {lr:g} | {steps} | {s['n']} | {100 * s['mean']:.2f} ± {100 * s['std']:.2f}"
                     f" | {100 * s['worst']:.2f} | {100 * s['success']:.0f}% | {solve} | {s['spikes']} |")
    return "\n".join(lines) + "\n"


def headline(g):
    """32 pairs: pick LR per model on val (seeds 0-1), then report all seeds at that LR."""
    by_model = defaultdict(dict)
    for key, runs in g.items():
        task, L, m, lr, steps = key
        if task == "assoc" and L == 32 and steps == 3000:
            by_model[m][lr] = runs
    rows = []
    for m, lrs in by_model.items():
        def sel(lr):
            sw = [r for r in lrs[lr] if r["seed"] in (0, 1)]
            return (st.mean(r["val_acc"] for r in sw), -st.mean(r["val_loss"] for r in sw)) if sw else (-1, 0)
        lr = max(lrs, key=sel)
        rows.append((("assoc", 32, m, lr, 3000), row(lrs[lr])))
    rows.sort(key=lambda kv: -kv[1]["mean"])
    return rows


HW_ORDER = ["phase", "amp", "detune", "damp", "det", "bits"]
HW_LABEL = dict(phase="phase noise (rad)", amp="amplitude noise (log std)", detune="detuning std (rad/dt)",
                damp="extra loss / finite-Q floor (per dt)", det="detector noise (x readout rms)",
                bits="DAC bits (I/Q)")


def hw_levels(runs, kind):
    keys = [k for k in runs[0]["hw_acc"] if k.startswith(kind + "_")]
    return sorted(float(k.split("_", 1)[1]) for k in keys)


def twin_runs(runs):
    """Runs with twin data; prefer dedicated twin reruns (tag hw) when a group has them."""
    runs = [r for r in runs if r.get("hw_acc")]
    return [r for r in runs if r.get("twin_only")] or runs


def twin_table(g):
    """Tolerance = largest level of each effect that keeps mean test acc >= 0.95 (bits: smallest bits)."""
    rows = [(k, v) for k, v in g.items() if twin_runs(v)]
    if not rows:
        return ""
    lines = ["### Digital twin (tolerance = worst level with mean acc >= 95%; specs = all effects combined)", "",
             "| task | len | model | seeds | clean | " + " | ".join(HW_ORDER) + " | rf_bench spec | photonic spec |",
             "|---|---|---|---|---|" + "---|" * len(HW_ORDER) + "---|---|"]
    for key, runs in sorted(rows, key=lambda kv: kv[0][:3]):
        runs = twin_runs(runs)
        cells = []
        for kind in HW_ORDER:
            lv = hw_levels(runs, kind)
            ok = [l for l in lv if st.mean(r["hw_acc"][f"{kind}_{l:g}"] for r in runs) >= 0.95]
            cells.append("-" if not ok else (f"{min(ok):g}" if kind == "bits" else f"{max(ok):g}"))
        spec = [f"{100 * st.mean(r['hw_acc'].get('spec_' + sp, float('nan')) for r in runs):.1f}"
                for sp in ("rf_bench", "photonic")]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(runs)} | {100 * st.mean(r['eval_acc'] for r in runs):.1f} | "
                     + " | ".join(cells) + f" | {spec[0]} | {spec[1]} |")
    return "\n".join(lines) + "\n"


def plots(g, rs, g_twin):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from coherence_theory import coherence
    except Exception as e:                                   # plotting is optional
        print(f"(skipping figures: {e})")
        return
    os.makedirs(FIGS, exist_ok=True)

    # Coherence law: accuracy vs fixed speed c with predicted coherence overlaid.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    cs_dense = np.logspace(np.log10(0.003), np.log10(1.0), 200)
    for harm, color, label in ((False, "C0", "plain K=8"), (True, "C3", "harmonic K=8")):
        pts = defaultdict(list)
        for (task, L, m, lr, steps), runs in g.items():
            mm = re.fullmatch(r"resonance_(h2_)?k8_c([\d.]+)", m)
            if task == "assoc" and L == 16 and mm and bool(mm.group(1)) == harm:
                pts[float(mm.group(2))] += [r["eval_acc"] for r in runs]
        if pts:
            c = sorted(pts)
            mu = [np.mean(pts[x]) for x in c]
            sd = [np.std(pts[x]) for x in c]
            axes[0].errorbar(c, mu, yerr=sd, fmt="o", color=color, capsize=3, label=f"{label} (measured)")
            axes[0].plot(cs_dense, [coherence(x, 8, harm) for x in cs_dense], "--", color=color,
                         label=f"{label} (predicted coherence)")
    axes[0].set(xscale="log", xlabel="rotation speed c", ylabel="assoc16 test acc / coherence",
                title="Content recall vs rotation speed")
    axes[0].legend(fontsize=7)
    pts = defaultdict(list)
    for (task, L, m, lr, steps), runs in g.items():
        mm = re.fullmatch(r"resonance_k8_c([\d.]+)", m)
        if task == "lag" and mm:
            pts[float(mm.group(1))] += [r["eval_acc"] for r in runs]
    if pts:
        c = sorted(pts)
        axes[1].errorbar(c, [np.mean(pts[x]) for x in c], yerr=[np.std(pts[x]) for x in c], fmt="o-", capsize=3)
    axes[1].set(xscale="log", xlabel="rotation speed c", ylabel="lag16 test acc",
                title="Position recall vs rotation speed (control)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "coherence_sweep.png"), dpi=150)
    plt.close(fig)

    # Hardware-noise robustness (32 pairs, all seeds/LRs that recorded it, best LR only via headline).
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, s in headline(g):
        runs = g[key]
        if not runs[0].get("noise_acc"):
            continue
        for ax, kind in zip(axes, ("phase", "amp")):
            lv = sorted({float(k.split("_")[1]) for k in runs[0]["noise_acc"] if k.startswith(kind)})
            ys = [[r["eval_acc"] for r in runs]] + [[r["noise_acc"][f"{kind}_{l:g}"] for r in runs] for l in lv]
            xs = [0.003] + lv
            ax.errorbar(xs, [np.mean(y) for y in ys], yerr=[np.std(y) for y in ys], fmt="o-", capsize=3, label=key[2])
    for ax, kind in zip(axes, ("phase", "amplitude")):
        ax.set(xscale="log", xlabel=f"{kind} noise std (leftmost point = no noise)", ylabel="assoc32 test acc",
               title=f"Robustness to {kind} noise on lambda and k")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "noise_robustness.png"), dpi=150)
    plt.close(fig)

    # Learning curves (val acc) for the headline models, mean over seeds.
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, s in headline(g):
        runs = [r for r in g[key] if r.get("val_curve")]
        if not runs:
            continue
        steps = [c[0] for c in runs[0]["val_curve"]]
        acc = np.array([[c[1] for c in r["val_curve"]] for r in runs if len(r["val_curve"]) == len(steps)])
        ax.plot(steps, acc.mean(0), label=key[2])
        ax.fill_between(steps, acc.min(0), acc.max(0), alpha=0.15)
    ax.set(xlabel="step", ylabel="val acc (mean, band = min..max over seeds)", title="assoc32 learning curves")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "assoc32_curves.png"), dpi=150)
    plt.close(fig)
    # Digital twin: accuracy vs each hardware effect, assoc32 (fallback: any length with twin data).
    twin = {k: twin_runs(v) for k, v in g_twin.items()}
    twin = {k: v for k, v in twin.items() if v}
    if twin:
        L = 32 if any(k[1] == 32 for k in twin) else sorted({k[1] for k in twin})[0]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, kind in zip(axes.flat, HW_ORDER):
            for key, runs in sorted(twin.items()):
                if key[1] != L:
                    continue
                lv = hw_levels(runs, kind)
                ys = [[r["hw_acc"][f"{kind}_{l:g}"] for r in runs] for l in lv]
                ax.errorbar(lv, [np.mean(y) for y in ys], yerr=[np.std(y) for y in ys], fmt="o-", capsize=2,
                            label=key[2], ms=3)
            ax.set(xscale="log", xlabel=HW_LABEL[kind], ylabel=f"assoc{L} test acc", ylim=(0, 1.02))
            if kind == "bits":
                ax.invert_xaxis()
            ax.axhline(0.95, color="gray", lw=0.6, ls=":")
        axes.flat[0].legend(fontsize=6)
        fig.suptitle("Digital twin: recall vs hardware imperfections (one effect at a time)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "digital_twin.png"), dpi=150)
        plt.close(fig)
    print(f"figures -> {FIGS}/")


def main():
    rs = load()
    if not rs:
        print(f"no results in {OUT}")
        return
    g_twin = group(rs)
    g = group([r for r in rs if not r.get("twin_only")])   # accuracy tables: main runs only
    md = ["# GPU results summary", "", f"{len(rs)} runs.", ""]
    md.append(fmt_table(headline(g), "32 pairs, LR selected on validation (seeds 0-1), all seeds at that LR"))
    others = sorted(((k, row(v)) for k, v in g.items()
                     if not (k[0] == "assoc" and k[1] == 32 and k[4] == 3000)), key=lambda kv: kv[0][:3])
    md.append(fmt_table(others, "All other settings"))
    md.append(twin_table(g_twin))
    text = "\n".join(md)
    print(text)
    with open(os.path.join(HERE, "gpu_summary.md"), "w") as f:
        f.write(text)
    plots(g, rs, g_twin)


if __name__ == "__main__":
    main()
