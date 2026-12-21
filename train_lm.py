"""Language-model benchmark on WikiText-103 (GPT-2 BPE).

    python lm_data.py                                               # once: tokenize to lm_data/*.bin
    python train_lm.py --model resonance_slow_h2_k8_robust_cv2 --bench 30      # throughput / memory only
    python train_lm.py --model transformer_rope --lr 1e-3 --tokens 30e6        # LR pilot
    python train_lm.py --model resonance_slow_h2_k8_robust_cv2 --lr 1e-3 --tokens 300e6

Every model uses the same embedding (tied with the output layer), width, depth, context, batch, token
budget and schedule; only the sequence-mixing layer differs. Runs are resumable from lm_ckpt/<run>.pt.

Eval (fixed, non-overlapping windows of the validation / test set):
  ppl          perplexity over all predicted tokens
  ppl_recall   perplexity on "recall" tokens: the bigram (x_t, x_{t+1}) already occurred earlier in the
               same window, so the next token can be looked up in context (the AR-hit split of Based / Zoology)
  ppl_other    perplexity on the remaining tokens
  ppl_by_pos   at --long-ctx (default 2048, 4x the training context): perplexity per 512-token block
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from models import build_model, stack_hidden

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "lm_data")
VOCAB = 50257
DYN_KEYS = ("log_speed", "omega_corr", "log_damp", "dt_proj", "domega_proj", "nu_log", "theta_log",
            "gamma_log", "huygens_mix", "log_A", "alpha_proj")


def load(split, data_dir=None):
    return np.memmap(os.path.join(data_dir or DATA, f"{split}.bin"), dtype=np.uint16, mode="r")


def batch_train(data, B, T, gen, device):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen).tolist()
    x = torch.from_numpy(np.stack([data[i:i + T + 1].astype(np.int64) for i in ix]))
    return x[:, :-1].to(device, non_blocking=True), x[:, 1:].to(device, non_blocking=True)


def windows(data, T, max_windows=None):
    n = (len(data) - 1) // T
    if max_windows:
        n = min(n, max_windows)
    for i in range(n):
        x = torch.from_numpy(data[i * T:i * T + T + 1].astype(np.int64))
        yield x[:-1], x[1:]


def hidden(model, x):
    """Final normalized hidden states (B, T, d), i.e. the model without its output layer."""
    h = model.embed(x)
    return model.norm(stack_hidden(model, h))


def token_nll(model, x, y, chunk=1024, grad=False):
    """Per-token NLL (B, T) without materializing all logits: the output layer runs on token chunks
    (recomputed in the backward pass when grad=True), so a 50k vocabulary fits next to other GPU jobs."""
    h = hidden(model, x).reshape(-1, model.embed.weight.shape[1])
    yf = y.reshape(-1)

    def piece(hc, yc):
        return F.cross_entropy(model.head(hc).float(), yc, reduction="none")

    out = []
    for i in range(0, len(yf), chunk):
        hc, yc = h[i:i + chunk], yf[i:i + chunk]
        out.append(torch.utils.checkpoint.checkpoint(piece, hc, yc, use_reentrant=False) if grad else piece(hc, yc))
    return torch.cat(out).view_as(y)


def recall_mask(x, y):
    """True where the bigram (x_t, y_t) occurred at an earlier position of the same row."""
    B, T = x.shape
    key = (torch.arange(B, device=x.device)[:, None] * VOCAB + x) * VOCAB + y          # unique per row+bigram
    flat = key.flatten()
    uniq, inv = torch.unique(flat, return_inverse=True)
    pos = torch.arange(B * T, device=x.device)
    first = torch.full((len(uniq),), B * T, device=x.device, dtype=torch.long).scatter_reduce(
        0, inv, pos, reduce="amin")
    return (pos > first[inv]).view(B, T)


@torch.no_grad()
def evaluate(model, data, T, device, batch=8, max_windows=None, by_pos_block=0):
    model.eval()
    tot = dict(all=[0.0, 0], recall=[0.0, 0], other=[0.0, 0])
    nblk = T // by_pos_block if by_pos_block else 0
    blk = [[0.0, 0] for _ in range(nblk)]
    xs, ys = [], []

    def flush():
        x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
        nll = token_nll(model, x, y)
        m = recall_mask(x, y)
        for name, sel in (("all", torch.ones_like(m)), ("recall", m), ("other", ~m)):
            tot[name][0] += nll[sel].sum().item()
            tot[name][1] += int(sel.sum())
        for b in range(nblk):
            s = nll[:, b * by_pos_block:(b + 1) * by_pos_block]
            blk[b][0] += s.sum().item()
            blk[b][1] += s.numel()
        xs.clear()
        ys.clear()

    for x, y in windows(data, T, max_windows):
        xs.append(x)
        ys.append(y)
        if len(xs) == batch:
            flush()
    if xs:
        flush()
    model.train()
    ppl = lambda s: math.exp(s[0] / max(s[1], 1))
    out = dict(ppl=ppl(tot["all"]), ppl_recall=ppl(tot["recall"]), ppl_other=ppl(tot["other"]),
               recall_frac=tot["recall"][1] / max(tot["all"][1], 1))
    if nblk:
        out["ppl_by_pos"] = [round(ppl(b), 3) for b in blk]
    return out


def make_model(name, d, layers, ctx, chunk, heads=4):
    model = build_model(name, VOCAB, d=d, n_layers=layers, max_len=ctx, heads=heads)
    torch.nn.init.normal_(model.embed.weight, std=0.02)          # GPT-2 init; N(0, 1) gives huge tied logits
    model.head.weight = model.embed.weight                       # tied embedding / output layer
    if model.head.bias is not None:
        torch.nn.init.zeros_(model.head.bias)
    for m in model.modules():
        if hasattr(m, "chunk"):
            m.chunk = chunk                                       # scan chunk length (memory vs speed)
    return model


def make_opt(model, lr, wd):
    dyn, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        if any(k in n for k in DYN_KEYS):
            dyn.append(p)                                         # wave / SSM dynamics: no decay, 0.25x LR
        elif p.dim() >= 2 and "embed" not in n:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]
    if dyn:
        groups.append(dict(params=dyn, weight_decay=0.0, lr=lr * 0.25))
    for g in groups:
        g["base_lr"] = g.get("lr", lr)
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--data-dir", default=DATA, help="directory with train.bin / valid.bin / test.bin")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--tokens", type=float, default=300e6, help="training token budget")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-windows", type=int, default=200, help="val windows during training (final eval: all)")
    p.add_argument("--long-ctx", type=int, default=2048)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--bench", type=int, default=0, help="only time this many steps, then exit")
    p.add_argument("--tag", default="")
    p.add_argument("--stop-at", type=int, default=0, help="stop at this step (short branch); no final evaluation")
    p.add_argument("--no-ckpt", action="store_true", help="never write checkpoints (short branches on shared disk)")
    p.add_argument("--resume-from", default="", help="branch from this checkpoint's full state (model, optimizer, "
                   "data order, step) with this run's LR; used only if this run has no checkpoint of its own")
    p.add_argument("--init-ckpt", default="", help="start from this checkpoint's weights (fresh optimizer), e.g. context extension")
    p.add_argument("--out-dir", default=os.path.join(HERE, "lm_results"))
    p.add_argument("--ckpt-dir", default=os.path.join(HERE, "lm_ckpt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    tok_per_step = a.batch * a.accum * a.ctx
    steps = int(a.tokens // tok_per_step)
    data_tag = "" if os.path.abspath(a.data_dir) == os.path.abspath(DATA) else "_" + os.path.basename(os.path.abspath(a.data_dir))
    head_tag = "" if a.heads == 4 else f"_h{a.heads}"
    run = f"lm_{a.model}{'_' + a.tag if a.tag else ''}_d{a.d}_l{a.layers}{head_tag}{data_tag}_lr{a.lr:g}_tok{a.tokens / 1e6:g}M_s{a.seed}"
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    out_path, ck_path = os.path.join(a.out_dir, run + ".json"), os.path.join(a.ckpt_dir, run + ".pt")
    if os.path.exists(out_path) and not a.bench:
        print(f"done already: {out_path}")
        return

    train, val, test = load("train", a.data_dir), load("valid", a.data_dir), load("test", a.data_dir)
    model = make_model(a.model, a.d, a.layers, max(a.ctx, a.long_ctx), a.chunk, a.heads).to(a.device)
    n_all = sum(p.numel() for p in model.parameters())
    n_emb = model.embed.weight.numel()
    opt = make_opt(model, a.lr, a.wd)
    gen = torch.Generator().manual_seed(a.seed)
    step, curve, t_train = 0, [], 0.0
    if os.path.exists(ck_path) and not a.bench:
        ck = torch.load(ck_path, map_location=a.device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        step, curve, t_train = ck["step"], ck["curve"], ck["t_train"]
        print(f"resumed at step {step}")
    elif a.resume_from:
        # branch: full state (weights, optimizer, data order, step) of another run, with this run's LR
        ck = torch.load(a.resume_from, map_location=a.device)
        bases = [g["base_lr"] for g in opt.param_groups]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        for g, b in zip(opt.param_groups, bases):
            g["base_lr"] = b
        gen.set_state(ck["gen"].cpu())
        step, curve, t_train = ck["step"], ck["curve"], ck["t_train"]
        print(f"branched from {a.resume_from} at step {step} with lr {a.lr:g}")
    elif a.init_ckpt:
        model.load_state_dict(torch.load(a.init_ckpt, map_location=a.device)["model"])
        print(f"initialized from {a.init_ckpt}")
    print(f"{run}: {n_all / 1e6:.1f}M params ({(n_all - n_emb) / 1e6:.1f}M non-embedding), "
          f"{steps} steps x {tok_per_step} tokens")

    def lr_at(s):
        return min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))

    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    skipped, t0, loss_acc = 0, time.time(), 0.0
    n_steps = a.bench or steps
    if a.stop_at:
        n_steps = min(n_steps, a.stop_at)                                # short branch: stop early
    while step < n_steps:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_at(step)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.accum):
            x, y = batch_train(train, a.batch, a.ctx, gen, a.device)
            loss = token_nll(model, x, y, grad=True).mean() / a.accum
            loss.backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if math.isfinite(tot) and torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
            if skipped > 50:
                raise RuntimeError("too many non-finite steps")
        step += 1
        loss_acc += tot
        if step % a.log_every == 0 or (a.bench and step == n_steps):
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.time() - t0
            t_train += dt
            tps = a.log_every * tok_per_step / dt if not a.bench else step * tok_per_step / t_train
            print(f"  step {step:6d}  loss {loss_acc / a.log_every:.4f}  {tps / 1e3:.1f}k tok/s"
                  + (f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if a.device.startswith("cuda") else ""),
                  flush=True)
            loss_acc, t0 = 0.0, time.time()
        if a.bench:
            continue
        if step % a.eval_every == 0 or step == steps:
            ev = evaluate(model, val, a.ctx, a.device, max_windows=a.eval_windows)
            curve.append(dict(step=step, tokens=step * tok_per_step, **ev))
            print(f"  [val] step {step}  ppl {ev['ppl']:.2f}  recall {ev['ppl_recall']:.2f}  other {ev['ppl_other']:.2f}",
                  flush=True)
            if not a.no_ckpt:
                tmp = ck_path + ".tmp"
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), step=step,
                                curve=curve, t_train=t_train), tmp)
                os.replace(tmp, ck_path)
            t0 = time.time()
    if a.bench:
        return
    if a.stop_at and step < steps:                                       # short branch: curve only, no final eval
        print("stopped at step", step, "curve", [(c["step"], round(c["ppl"], 2)) for c in curve[-4:]])
        return

    final_val = evaluate(model, val, a.ctx, a.device)
    final_test = evaluate(model, test, a.ctx, a.device)
    long = evaluate(model, val, a.long_ctx, a.device, batch=2, by_pos_block=a.ctx)
    res = dict(model=a.model, tag=a.tag, d=a.d, layers=a.layers, heads=a.heads, data_dir=a.data_dir,
               ctx=a.ctx, lr=a.lr, tokens=steps * tok_per_step,
               seed=a.seed, params=n_all, params_non_embedding=n_all - n_emb, val=final_val, test=final_test,
               long_ctx=a.long_ctx, val_long=long, curve=curve, skipped_steps=skipped,
               train_hours=round(t_train / 3600, 2),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device.startswith("cuda") else None)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, out_path)
    print(f"val ppl {final_val['ppl']:.2f} (recall {final_val['ppl_recall']:.2f}, other {final_val['ppl_other']:.2f}) "
          f"| test ppl {final_test['ppl']:.2f} | {a.long_ctx}-token ppl by block {long['ppl_by_pos']}")


if __name__ == "__main__":
    main()
