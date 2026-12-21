"""Resumable, multi-seed GPU experiment queue (replaces run_gpu_queue.sh / .ps1).

Every job is one (task, model, length, lr, steps, seed) run of train.py, written to
gpu_results/<run>.json. Finished jobs are skipped, so the queue can be stopped and restarted at any time.
Jobs run in parallel on one GPU (`--workers`); a job that hits CUDA OOM (e.g. another process on the GPU
grew) is retried after a pause.

    python run_queue.py --list                         # show every job and whether it is done
    python run_queue.py --tiers 0 --workers 2          # headline robustness study only
    python run_queue.py --workers 2                    # all tiers in priority order
    python summarize.py                                # tables + figures from gpu_results/

Tiers (priority order):
  0a  LR sweep on 32 pairs, seeds 0-1, every main model                 (select LR on the val set)
  0b  same models at their best LR, seeds 2-4                           (5 seeds total per model)
  1   coherence law: fixed-speed sweep on assoc16 + lag control, 3 seeds
  2   capacity: 48 and 64 pairs, larger state, 3 seeds, longer training
  3   generalization of the redesign to copy / induction, 3 seeds
  5   key-distance-1 fix: delayed write (_dw) vs oversampling distance 1-2 in training (tag rf), 5 seeds
  4   hardware digital twin: plain (hardware-first) and harmonic models, clean vs noise-aware training,
      evaluated under finite Q, detuning, phase/amp noise, detector noise and DAC quantization, 3 seeds
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, LOGS = os.path.join(HERE, "gpu_results"), os.path.join(HERE, "gpu_logs")
NOISE = "0.01,0.03,0.1,0.3"

MAIN = ["resonance_slow_h2_k8",              # paper model as on CPU
        "resonance_slow_h2_k8_robust",       # + write gate + unit-norm q/k waves
        "resonance_slow_h2_k8_robust_rbw",   # + read-before-write
        "resonance_slow_h2_k8_tied",         # tied q = k ablation
        "resonance_slow_k44",                # state-matched plain control
        "based", "mamba2", "gla", "gdn", "transformer_abs_conv"]
LRS = [3e-4, 1e-3, 3e-3]


CV2_MODELS = ["resonance_slow_h2_k8_robust_cv2", "resonance_slow_h2_k8_cv2", "based_cv2", "mamba2_cv2",
              "gla_cv2", "gdn_cv2", "transformer_abs_cv2"]
TRAIN_HW = "phase=0.05,amp=0.05,detune=0.001,det=0.03"     # noise-aware training ("tn")


def run_name(task, model, length, lr, steps, seed, tag=""):  # must match train.run_name
    return f"{task}_{model}{'_' + tag if tag else ''}_L{length or 'def'}_lr{lr:g}_st{steps}_s{seed}"


def job(task, model, length, lr, steps, seed, extra=(), tag=""):
    extra = list(extra) + (["--tag", tag] if tag else [])
    return dict(task=task, model=model, length=length, lr=lr, steps=steps, seed=seed, extra=extra,
                name=run_name(task, model, length, lr, steps, seed, tag))


def best_lr(task, model, length, steps, seeds=(0, 1)):
    """LR with the highest mean val accuracy (ties -> lower val loss) over the sweep seeds; None if not done."""
    scores = {}
    for lr in LRS:
        rs = []
        for s in seeds:
            p = os.path.join(OUT, run_name(task, model, length, lr, steps, s) + ".json")
            if not os.path.exists(p):
                return None
            rs.append(json.load(open(p)))
        scores[lr] = (sum(r["val_acc"] for r in rs) / len(rs), -sum(r["val_loss"] for r in rs) / len(rs))
    return max(scores, key=scores.get)


def tier_jobs(tier):
    J = []
    if tier == "0a":
        for lr in LRS:
            for s in (0, 1):
                for m in MAIN:
                    J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "0b":
        for m in MAIN:
            lr = best_lr("assoc", m, 32, 3000)
            if lr is None:
                continue                                    # 0a not finished for this model yet
            for s in (2, 3, 4):
                J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "1":
        for s in (0, 1, 2):
            for c in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2):
                for m in (f"resonance_k8_c{c}", f"resonance_h2_k8_c{c}"):
                    J.append(job("assoc", m, 16, 1e-3, 2000, s))
            for c in (0.005, 0.02, 0.1, 0.3, 0.7):
                J.append(job("lag", f"resonance_k8_c{c}", 16, 1e-3, 2000, s))
            J.append(job("lag", "transformer_abs_conv", 16, 1e-3, 2000, s))
    elif tier == "2":
        for s in (0, 1, 2):
            for m in ("resonance_slow_h2_k8_robust", "resonance_slow_h2_k8", "transformer_abs_conv"):
                J.append(job("assoc", m, 48, 1e-3, 5000, s))
            for m in ("resonance_slow_h2_k8_robust", "resonance_slow_h2_k12_robust",
                      "resonance_slow_h2_k16_robust", "based", "mamba2", "gla", "transformer_abs_conv"):
                J.append(job("assoc", m, 64, 1e-3, 10000, s))
    elif tier == "3":
        for s in (0, 1, 2):
            for task, L in (("copy", 256), ("induction", 256)):
                for m in ("resonance_slow_h2_k8", "resonance_slow_h2_k8_robust", "mamba2", "transformer_abs_conv"):
                    J.append(job(task, m, L, 1e-3, 3000, s))
    elif tier == "4":
        for s in (0, 1, 2):
            for L in (16, 32):
                for m in ("resonance_slow_k8_robust", "resonance_slow_h2_k8_robust", "resonance_slow_h2_k8"):
                    # assoc32 h2 runs at lr 1e-3 share their name with tier 0a/0b runs that had no twin sweep;
                    # tag them "hw" so they run separately (summarize.py uses them for the twin table only).
                    hw_tag = "hw" if (L == 32 and m != "resonance_slow_k8_robust") else ""
                    J.append(job("assoc", m, L, 1e-3, 3000, s, ["--hw-sweep"], tag=hw_tag))
                    J.append(job("assoc", m, L, 1e-3, 3000, s, ["--hw-sweep", "--train-hw", TRAIN_HW], tag="tn"))
            # Minimal hardware demo: one physical layer, plain K=8.
            for tag, extra in (("l1", []), ("l1_tn", ["--train-hw", TRAIN_HW])):
                J.append(job("assoc", "resonance_slow_k8_robust", 16, 1e-3, 3000, s,
                             ["--hw-sweep", "--layers", "1", *extra], tag=tag))
    elif tier == "5":
        # Key-distance-1 blind spot (h2 models miss the query that follows the last pair): architecture fix
        # (delayed write, _dw) vs training-data fix (oversample distance 1-2, tag rf), at each model's 0a LR.
        for s in (0, 1, 2, 3, 4):
            J.append(job("assoc", "resonance_slow_h2_k8_robust_dw", 32, 1e-3, 3000, s, ["--noise-levels", NOISE]))
            J.append(job("assoc", "resonance_slow_h2_k8_robust", 32, 1e-3, 3000, s,
                         ["--noise-levels", NOISE, "--recent-frac", "0.25"], tag="rf"))
            J.append(job("assoc", "resonance_slow_h2_k8_dw", 32, 3e-3, 3000, s, ["--noise-levels", NOISE]))
        for s in (0, 1, 2):
            J.append(job("assoc", "resonance_slow_h2_k8_robust_dw", 32, 1e-3, 3000, s,
                         ["--noise-levels", NOISE, "--recent-frac", "0.25"], tag="rf"))
    elif tier == "6":
        # Probe (probe_d1.py): with a 4-token conv some seeds store pair i one pair late (at value 2i+3),
        # so the last pair is unwritten at the first query. A 2-token conv cannot see k_i at 2i+3.
        for s in (0, 1, 2, 3, 4):
            J.append(job("assoc", "resonance_slow_h2_k8_robust_cv2", 32, 1e-3, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "7":
        # Validate the 2-token conv (cv2) everywhere, in priority order.
        # (a) fairness: baselines with the same 2-token conv, each at its tier-0a LR, 5 seeds; plain h2 too
        for s in (0, 1, 2, 3, 4):
            for m, lr in (("resonance_slow_h2_k8_cv2", 3e-3), ("based_cv2", 3e-3), ("mamba2_cv2", 3e-3),
                          ("gla_cv2", 1e-3), ("gdn_cv2", 3e-3), ("transformer_abs_cv2", 3e-3)):
                J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
        # (b) digital twin, clean and noise-aware training
        for s in (0, 1, 2):
            for L in (16, 32):
                J.append(job("assoc", "resonance_slow_h2_k8_robust_cv2", L, 1e-3, 3000, s, ["--hw-sweep"],
                             tag="hw" if L == 32 else ""))
                J.append(job("assoc", "resonance_slow_h2_k8_robust_cv2", L, 1e-3, 3000, s,
                             ["--hw-sweep", "--train-hw", TRAIN_HW], tag="tn"))
        # (c) copy / induction at length 256
        for s in (0, 1, 2):
            for task in ("copy", "induction"):
                J.append(job(task, "resonance_slow_h2_k8_robust_cv2", 256, 1e-3, 3000, s))
        # (d) capacity: 48 and 64 pairs
        for s in (0, 1, 2):
            J.append(job("assoc", "resonance_slow_h2_k8_robust_cv2", 48, 1e-3, 5000, s))
            for m in ("resonance_slow_h2_k8_robust_cv2", "resonance_slow_h2_k12_robust_cv2",
                      "resonance_slow_h2_k16_robust_cv2"):
                J.append(job("assoc", m, 64, 1e-3, 10000, s))
    elif tier == "8a":
        # Pre-submission (2026-12-10): LR sweep for every 2-token-conv model (tier 7 reused the 4-token LR).
        # Runs that tier 7 already did at one LR share their name and are skipped.
        for lr in LRS:
            for s in (0, 1):
                for m in CV2_MODELS:
                    J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "8b":
        for m in CV2_MODELS:
            lr = best_lr("assoc", m, 32, 3000)
            if lr is None:
                continue
            for s in (2, 3, 4):
                J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "8c":
        # Coherence law re-run with the paper model's write path (robust + 2-token conv), plain and harmonic.
        for s in (0, 1, 2):
            for c in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2):
                for m in (f"resonance_k8_c{c}_robust_cv2", f"resonance_h2_k8_c{c}_robust_cv2"):
                    J.append(job("assoc", m, 16, 1e-3, 2000, s))
    elif tier == "8d":
        # K=16 at 64 pairs: seed 1 stuck on a plateau at lr 1e-3. Lower LR for seed 1, two more seeds at 1e-3.
        J.append(job("assoc", "resonance_slow_h2_k16_robust_cv2", 64, 5e-4, 10000, 1))
        J.append(job("assoc", "resonance_slow_h2_k16_robust_cv2", 64, 3e-4, 10000, 1))
        for s in (3, 4):
            J.append(job("assoc", "resonance_slow_h2_k16_robust_cv2", 64, 1e-3, 10000, s))
    elif tier == "8e":
        # 2026-12-11: main model switched to K=12 (LM result). Give it the synthetic rows K=8 has.
        for s in range(5):
            J.append(job("assoc", "resonance_slow_h2_k12_robust_cv2", 32, 1e-3, 3000, s, ["--noise-levels", NOISE]))
        for s in (0, 1, 2):
            for task in ("copy", "induction"):
                J.append(job(task, "resonance_slow_h2_k12_robust_cv2", 256, 1e-3, 3000, s))
    elif tier == "8f":
        # 2026-12-11: is the coherence edge "cannot learn" or "learns late"? 3x the steps of 8c near the edge.
        for s in (0, 1, 2):
            for c in (0.03, 0.04, 0.05, 0.07):
                for m in (f"resonance_h2_k8_c{c}", f"resonance_h2_k8_c{c}_robust_cv2"):
                    J.append(job("assoc", m, 16, 1e-3, 6000, s))
    elif tier == "8g":
        # 2026-12-12: 8f solved c=0.07 >> c*. Selective dt scales the phase (phase = dt * c * k), so the model can slow
        # its own clock. (a) strict law test with dt frozen to 1 ("fixed"); (b) save selective models to measure dt.
        for s in (0, 1, 2):
            for c in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1):
                J.append(job("assoc", f"resonance_fixed_h2_k8_c{c}_robust_cv2", 16, 1e-3, 6000, s))
        for c in (0.005, 0.03, 0.07):
            J.append(job("assoc", f"resonance_h2_k8_c{c}_robust_cv2", 16, 1e-3, 6000, 0,
                         ["--save-dir", os.path.join(HERE, "ckpt_dt")], tag="sv"))
    elif tier == "8h":
        # 2026-12-12: fixed-dt models still learn above c*. Save them to measure where the key energy sits
        # (prediction: energy moves to low-frequency features so that c * bandwidth stays bounded).
        for c in (0.005, 0.02, 0.05, 0.1):
            J.append(job("assoc", f"resonance_fixed_h2_k8_c{c}_robust_cv2", 16, 1e-3, 6000, 0,
                         ["--save-dir", os.path.join(HERE, "ckpt_dt")], tag="sv"))
    elif tier in ("9a", "9b"):
        # 2026-12-13: Selective RoPE (GLA) and Mamba-3 SISO baselines in the shared shell, plus our final model
        # with tied damping on the rotating-frame fast path (_rf). Same protocol as 8a/8b.
        models9 = ["srope_cv2", "srope", "mamba3", "mamba3_cv2", "resonance_slow_h2_k8_robust_cv2_rf"]
        if tier == "9a":
            for lr in LRS:
                for s in (0, 1):
                    for m in models9:
                        J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
        else:
            for m in models9:
                lr = best_lr("assoc", m, 32, 3000)
                if lr is not None:
                    for s in (2, 3, 4):
                        J.append(job("assoc", m, 32, lr, 3000, s, ["--noise-levels", NOISE]))
    elif tier == "9p":
        # 2026-12-13: pilot-tone carrier recovery. Co-frequency heads (all modes at speed c), frozen clock, with and
        # without the pilot. Prediction: without the pilot, content recall fails once c * lag spans the carrier's
        # zero crossings; with it, recall is independent of c, and the pilot phase carries position (lag task).
        for s in (0, 1, 2):
            for c in (0.03, 0.1, 0.3, 1.0):
                for v in ("cof", "cof_pilot"):
                    J.append(job("assoc", f"resonance_fixed_h2_k8_c{c}_{v}_robust_cv2", 16, 1e-3, 3000, s))
            for c in (0.03, 0.3):
                for v in ("cof", "cof_pilot"):
                    J.append(job("lag", f"resonance_fixed_h2_k8_c{c}_{v}_robust_cv2", 16, 1e-3, 3000, s))
    elif tier == "9q":
        # 2026-12-13: pilot follow-up -- more seeds, longer training at c=1, and the ladder (non-co-frequency) control
        # (prediction: with a ladder the pilot cannot undo the dephasing across modes, so it helps much less).
        for s in (3, 4, 5):
            for c in (0.3, 1.0):
                J.append(job("assoc", f"resonance_fixed_h2_k8_c{c}_cof_pilot_robust_cv2", 16, 1e-3, 3000, s))
        for s in (0, 1, 2):
            J.append(job("assoc", "resonance_fixed_h2_k8_c1.0_cof_pilot_robust_cv2", 16, 1e-3, 6000, s))
            for c in (0.1, 0.3):
                J.append(job("assoc", f"resonance_fixed_h2_k8_c{c}_pilot_robust_cv2", 16, 1e-3, 3000, s))
    elif tier == "9c":
        # 2026-12-13: capacity at fixed state (88 real key dims / 44 harmonic features per head): 64 and 128 pairs.
        for s in (0, 1, 2):
            for m in ("resonance_slow_h2_k8_robust_cv2", "mamba3_cv2", "mamba2_cv2", "srope", "gla"):
                J.append(job("assoc", m, 64, 1e-3, 10000, s))
            # small fixed state: harmonic K=4 (14 complex = 28 real features) vs 28-dim baselines, 32 pairs
            for m in ("resonance_slow_h2_k4_robust_cv2", "resonance_slow_k14_robust_cv2", "mamba3_cv2_n28",
                      "mamba2_cv2_n28", "srope_n28", "gla_n28"):
                J.append(job("assoc", m, 32, 1e-3, 5000, s))
    return J


def done(j):
    return os.path.exists(os.path.join(OUT, j["name"] + ".json"))


def execute(j, py, retries=3):
    log = os.path.join(LOGS, j["name"] + ".log")
    cmd = [py, os.path.join(HERE, "train.py"), "--task", j["task"], "--models", j["model"],
           "--length", str(j["length"]), "--lr", str(j["lr"]), "--steps", str(j["steps"]),
           "--seed", str(j["seed"]), "--wave-opt", "--log-every", "250",
           "--out-dir", OUT, "--out", os.devnull, *j["extra"]]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for attempt in range(retries + 1):
        t0 = time.time()
        with open(log, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        if rc == 0 and done(j):
            r = json.load(open(os.path.join(OUT, j["name"] + ".json")))
            print(f"[ok]   {j['name']}  acc {r['eval_acc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            return True
        oom = "OutOfMemoryError" in open(log).read()
        print(f"[fail] {j['name']} rc={rc}{' (OOM)' if oom else ''}, attempt {attempt + 1}", flush=True)
        if not oom:
            return False
        time.sleep(120)                                       # wait for GPU memory to free up
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiers", default="0a,0b,4,1,2,3")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--list", action="store_true")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    tiers = [t.strip() for t in args.tiers.split(",")]
    if args.tiers.strip() == "0":
        tiers = ["0a", "0b"]

    for t in tiers:
        jobs = tier_jobs(t)
        todo = [j for j in jobs if not done(j)]
        print(f"== tier {t}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
        if t == "0b" and not jobs:
            print("   (needs tier 0a results first)")
        if args.list:
            for j in jobs:
                print(f"   {'done' if done(j) else 'todo'}  {j['name']}")
            continue
        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(lambda j: execute(j, args.python), todo))
    if not args.list:
        print("Queue finished. Run: python summarize.py")


if __name__ == "__main__":
    main()
