"""Benchmark wave-propagation models against a Transformer and an LRU on synthetic tasks.

Examples:
    python train.py                                   # all tasks, all models, defaults
    python train.py --task assoc --steps 3000
    python train.py --task copy --length 256 --models lru,wave_linear
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from models import MODEL_NAMES, build_model
from tasks import IGNORE, TASKS


def accuracy(logits, y):
    mask = y != IGNORE
    return (logits.argmax(-1)[mask] == y[mask]).float().mean().item()


def assoc_distances(x, y):
    """For assoc recall: tokens between the stored value and the query, per scored position."""
    n_ctx = (y[0] == IGNORE).sum().item()                       # 2 * n_pairs
    keys = x[:, 0:n_ctx:2]                                      # (B, n_pairs)
    q_pos = torch.arange(n_ctx, x.shape[1], device=x.device)
    match = keys[:, None, :] == x[:, n_ctx:, None]              # (B, n_queries, n_pairs)
    pair_idx = match.float().argmax(-1)
    return q_pos[None, :] - (2 * pair_idx + 1)                  # (B, n_queries)


def oversample_recent(x, y, frac, gen):
    """Training-only: in a fraction of sequences, query 0 or 1 asks for the last pair (key distance 1 or 2).

    Under the uniform task only ~1/n_pairs of first queries hit distance 1, so that case gets almost no
    gradient. Val/test sets are never changed."""
    x, y = x.clone(), y.clone()
    n_ctx = (y[0] == IGNORE).sum().item()
    rows = (torch.rand(x.shape[0], generator=gen) < frac).nonzero().flatten()
    j = torch.randint(0, 2, (len(rows),), generator=gen)
    x[rows, n_ctx + j] = x[rows, n_ctx - 2]                     # last key
    y[rows, n_ctx + j] = x[rows, n_ctx - 1]                     # its value
    return x, y


TEST_SEED, VAL_SEED = 12345, 777     # test set = the CPU-era eval set; val set is used for model/LR selection


HW_KEYS = dict(amp="amp_noise", phase="phase_noise", detune="detune", damp="extra_damp",
               det="det_noise", bits="dac_bits", gain="gain_err")
# Digital-twin sweep: one effect at a time, then two combined hardware specs.
HW_SWEEP = dict(phase=[0.01, 0.03, 0.1, 0.3], amp=[0.01, 0.03, 0.1, 0.3],
                detune=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], damp=[1e-3, 3e-3, 1e-2, 3e-2, 0.1],
                det=[0.01, 0.03, 0.1, 0.3, 1.0], bits=[8, 6, 4, 3, 2],
                gain=[0.03, 0.1, 0.3, 1.0])
HW_SPECS = {"rf_bench": dict(phase=0.01, amp=0.01, detune=1e-4, damp=1e-3, det=0.01, bits=8),
            "photonic": dict(phase=0.05, amp=0.03, detune=1e-3, damp=1e-2, det=0.03, bits=6)}


def set_hw(model, **kw):
    """Set hardware effects (keys of HW_KEYS) on every resonance layer; unset keys go back to ideal."""
    n = 0
    for m in model.modules():
        if hasattr(m, "phase_noise"):
            for k, attr in HW_KEYS.items():
                setattr(m, attr, type(getattr(m, attr))(kw.get(k, 0)))
            n += 1
    return n


def set_noise(model, amp=0.0, phase=0.0):
    return set_hw(model, amp=amp, phase=phase)


def parse_hw(s):
    """'phase=0.05,amp=0.05' -> dict"""
    out = {}
    for item in filter(None, (s or "").split(",")):
        k, v = item.split("=")
        assert k in HW_KEYS, f"unknown hardware key {k}; choose from {list(HW_KEYS)}"
        out[k] = float(v)
    return out


def run_name(task, model_name, args):
    tag = f"_{args.tag}" if getattr(args, "tag", "") else ""
    return f"{task}_{model_name}{tag}_L{args.length or 'def'}_lr{args.lr:g}_st{args.steps}_s{args.seed}"


@torch.no_grad()
def evaluate(model, make_batch, n, device, chunk=64, by_distance=False, seed=TEST_SEED):
    """Held-out accuracy and loss (fixed eval set); optionally error rate by key distance."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    dist_err, dist_cnt = {}, {}
    gen = torch.Generator().manual_seed(seed)         # same eval set for every model
    for _ in range(math.ceil(n / chunk)):
        x, y = make_batch(chunk, gen)
        x, y = x.to(device), y.to(device)
        mask = y != IGNORE
        logits = model(x)
        pred = logits.argmax(-1)
        loss_sum += F.cross_entropy(logits[mask], y[mask], reduction="sum").item()
        correct += (pred[mask] == y[mask]).sum().item()
        total += mask.sum().item()
        if by_distance:
            n_ctx = (y[0] == IGNORE).sum().item()
            wrong = (pred[:, n_ctx:] != y[:, n_ctx:]).flatten().tolist()
            for dist, w in zip(assoc_distances(x, y).flatten().tolist(), wrong):
                b = dist if dist < 8 else 8 * (dist // 8)          # single tokens below 8, then buckets of 8
                dist_err[b] = dist_err.get(b, 0) + w
                dist_cnt[b] = dist_cnt.get(b, 0) + 1
    model.train()
    out = dict(acc=correct / total, loss=loss_sum / total)
    if by_distance:
        out["err_by_distance"] = {(str(b) if b < 8 else f"{b}-{b + 7}"): round(dist_err[b] / dist_cnt[b], 5)
                                  for b in sorted(dist_cnt)}
    return out


def run(model_name, task, args, device):
    fn, vocab, length_key = TASKS[task]
    kw = {length_key: args.length} if args.length else {}
    make_batch = lambda b, g: fn(b, g, **kw)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    x0, _ = make_batch(1, torch.Generator().manual_seed(0))
    model = build_model(model_name, vocab, d=args.d, n_layers=args.layers,
                        max_len=x0.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if args.wave_opt:
        # SSM practice: wave dynamics (speed, damping, step size) get no weight decay -- decay would pull
        # log-parameters toward 0, i.e. faster rotation and faster forgetting -- and a lower learning rate.
        dyn_keys = ("log_speed", "omega_corr", "log_damp", "dt_proj", "domega_proj",
                    "nu_log", "theta_log", "gamma_log", "huygens_mix", "log_A", "alpha_proj")
        dyn = [p for n, p in model.named_parameters() if any(k in n for k in dyn_keys)]
        rest = [p for n, p in model.named_parameters() if not any(k in n for k in dyn_keys)]
        opt = torch.optim.AdamW([dict(params=rest, weight_decay=0.01),
                                 dict(params=dyn, weight_decay=0.0, lr=args.lr * 0.25)], lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, min(100, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / args.steps)))

    print(f"\n[{task}] {model_name}: {n_params:,} params, seq len {x0.shape[1]}, lr {args.lr:g}, seed {args.seed}")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_hw = parse_hw(args.train_hw)
    if train_hw and not set_hw(model, **train_hw):
        print("  (no resonance layers: --train-hw ignored)")
    curve, solve_step, skipped, spikes = [], None, 0, 0
    best_loss = float("inf")
    for step in range(1, args.steps + 1):
        x, y = make_batch(args.batch, gen)
        if task == "assoc" and args.recent_frac > 0:
            x, y = oversample_recent(x, y, args.recent_frac, gen)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            # Non-finite guard: drop the step instead of poisoning the weights; abort if it keeps happening.
            skipped += 1
            sched.step()
            if skipped > 50:
                print("  !! more than 50 non-finite losses, aborting run")
                break
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        lv = loss.item() if (step % 10 == 0) else None
        if lv is not None:
            if best_loss < 0.1 and lv > 10 * best_loss and lv > 0.05:
                spikes += 1                                        # post-solve instability counter
            best_loss = min(best_loss, lv)
        if step % args.log_every == 0 or step == args.steps:
            print(f"  step {step:5d}  loss {loss.item():.4f}  batch acc {accuracy(logits, y):.3f}"
                  f"  ({time.time() - t0:.0f}s)")
        if args.val_every and (step % args.val_every == 0 or step == args.steps):
            set_hw(model)
            v = evaluate(model, make_batch, args.val_size, device, seed=VAL_SEED)
            set_hw(model, **train_hw)
            curve.append((step, round(v["acc"], 5), round(v["loss"], 5)))
            if solve_step is None and v["acc"] >= args.solve_acc:
                solve_step = step

    set_hw(model)
    val = evaluate(model, make_batch, args.val_size, device, seed=VAL_SEED)
    ev = evaluate(model, make_batch, args.eval_size, device, by_distance=task == "assoc")
    noise = {}
    if args.noise_levels and set_noise(model):
        for kind in ("phase", "amp"):
            for lvl in args.noise_levels:
                set_noise(model, **{kind: lvl})
                torch.manual_seed(999)
                noise[f"{kind}_{lvl:g}"] = round(evaluate(model, make_batch, args.eval_size, device)["acc"], 5)
        set_noise(model)
    hw = {}
    if args.hw_sweep and set_hw(model):
        n = args.hw_eval_size
        for kind, levels in HW_SWEEP.items():
            for lvl in levels:
                set_hw(model, **{kind: lvl})
                torch.manual_seed(999)
                hw[f"{kind}_{lvl:g}"] = round(evaluate(model, make_batch, n, device)["acc"], 5)
        for spec, spec_kw in HW_SPECS.items():
            set_hw(model, **spec_kw)
            torch.manual_seed(999)
            hw[f"spec_{spec}"] = round(evaluate(model, make_batch, n, device)["acc"], 5)
        set_hw(model)
        print(f"     digital twin: {hw}")
    secs = time.time() - t0
    print(f"  -> eval acc {ev['acc']:.4f}  eval loss {ev['loss']:.5f}  (val acc {val['acc']:.4f},"
          f" solved at {solve_step}, spikes {spikes}, skipped {skipped})")
    if "err_by_distance" in ev:
        print(f"     error by key distance: {ev['err_by_distance']}")
    if noise:
        print(f"     noise robustness: {noise}")
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.save_dir, run_name(task, model_name, args) + ".pt"))
    return dict(task=task, model=model_name, params=n_params, length=args.length, lr=args.lr,
                seed=args.seed, steps=args.steps, wave_opt=args.wave_opt,
                eval_acc=ev["acc"], eval_loss=ev["loss"], val_acc=val["acc"], val_loss=val["loss"],
                err_by_distance=ev.get("err_by_distance"), solve_step=solve_step, loss_spikes=spikes,
                skipped_steps=skipped, val_curve=curve, noise_acc=noise or None, hw_acc=hw or None,
                train_hw=train_hw or None, tag=args.tag, recent_frac=args.recent_frac, layers=args.layers,
                peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20) if device.startswith("cuda") else None,
                seconds=round(secs, 1))


def main():
    sys.stdout.reconfigure(line_buffering=True)   # show progress live when output is redirected to a log
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="all", choices=["all", *TASKS])
    p.add_argument("--models", default=",".join(MODEL_NAMES),
                   help=f"comma-separated subset of {MODEL_NAMES}")
    p.add_argument("--length", type=int, default=None,
                   help="difficulty: n_pairs for assoc, seq_len for copy/induction")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--eval-size", type=int, default=1024)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results.json")
    p.add_argument("--save-dir", default=None, help="save trained weights here")
    p.add_argument("--val-every", type=int, default=250, help="val-set eval interval (0 = off)")
    p.add_argument("--val-size", type=int, default=512)
    p.add_argument("--solve-acc", type=float, default=0.99, help="val acc that counts as solved")
    p.add_argument("--noise-levels", type=lambda s: [float(v) for v in s.split(",") if v], default=[],
                   help="eval-time hardware noise std levels, e.g. 0.01,0.03,0.1,0.3")
    p.add_argument("--hw-sweep", action="store_true", help="digital-twin eval: hardware effects one at a time + specs")
    p.add_argument("--hw-eval-size", type=int, default=512)
    p.add_argument("--train-hw", default="", help="hardware effects during training, e.g. phase=0.05,amp=0.05,detune=1e-3")
    p.add_argument("--recent-frac", type=float, default=0.0,
                   help="assoc training only: fraction of sequences whose query 0/1 targets the last pair")
    p.add_argument("--tag", default="", help="extra tag in the run name (e.g. tn for noise-aware training)")
    p.add_argument("--out-dir", default=None,
                   help="write one JSON per run here and skip runs whose JSON exists (resumable queue)")
    p.add_argument("--wave-opt", action="store_true",
                   help="no weight decay and 0.25x learning rate for wave-dynamics parameters")
    args = p.parse_args()

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    tasks = list(TASKS) if args.task == "all" else [args.task]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = []
    for t in tasks:
        for m in models:
            path = os.path.join(args.out_dir, run_name(t, m, args) + ".json") if args.out_dir else None
            if path and os.path.exists(path):
                with open(path) as f:
                    results.append(json.load(f))
                print(f"skip {path} (done)")
                continue
            r = run(m, t, args, args.device)
            results.append(r)
            if path:
                os.makedirs(args.out_dir, exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(r, f, indent=2)
                os.replace(path + ".tmp", path)

    print(f"\n{'task':<10} {'model':<26} {'params':>9} {'acc':>7} {'loss':>9} {'time':>7}")
    for r in results:
        print(f"{r['task']:<10} {r['model']:<26} {r['params']:>9,} {r['eval_acc']:>7.4f}"
              f" {r['eval_loss']:>9.5f} {r['seconds']:>6.0f}s")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
