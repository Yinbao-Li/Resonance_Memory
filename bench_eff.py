"""Efficiency table for the 124M models (d768, L12, h12), same numerics as training (fp32 + TF32, same compile flags).

Per model:
  params / non-embedding params
  recurrent state per layer (reals) -- Transformer: KV cache per layer at T tokens
  train: tokens/s and peak memory for one optimizer step at batch 16 x 512 (the training protocol)
  prefill (no grad): tokens/s and peak memory at T = 512, 2048, 8192 with ~16k tokens per batch

    python bench_eff.py --out lm_results/bench_eff.json   # run on an otherwise idle GPU
"""
import argparse
import json
import time

import torch

import models
import train_lm as tl

MODELS = {
    "Transformer": "transformer_rope",
    "Mamba-3": "mamba3",
    "Gated DeltaNet": "gdn",
    "ResoMemo": "resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer",
}


def state_reals(model, T):
    """Recurrent state per layer in real numbers (complex counts 2); Transformer: K and V cache at T tokens."""
    L = model.layers[0] if hasattr(model, "layers") else None
    if isinstance(L, models.ResonanceLayer):
        F = L.K + (L.K * (L.K + 1) // 2 if L.harmonic else 0)
        return L.H * L.dv * F * 2
    if isinstance(L, (models.Mamba3Layer, models.LinearAttnLayer)):
        return L.H * L.dv * L.n
    d = model.embed.weight.shape[1]
    return 2 * T * d


def sync():
    torch.cuda.synchronize()


def timeit(fn, warm=5, rep=10):
    for _ in range(warm):
        fn()
    sync()
    t = time.time()
    for _ in range(rep):
        fn()
    sync()
    return (time.time() - t) / rep


def bench(name, ctxs, dev="cuda", B=16, prefill_tok=16384):
    torch.manual_seed(0)
    model = tl.make_model(name, 768, 12, max(ctxs), 32, heads=12).to(dev)
    n_all = sum(p.numel() for p in model.parameters())
    n_emb = model.embed.weight.numel()
    res = dict(model=name, params=n_all, params_nonemb=n_all - n_emb,
               state_per_layer={str(T): state_reals(model, T) for T in ctxs})
    # training step (batch 16 x 512, AdamW, grad clip), as in train_lm.py
    opt = tl.make_opt(model, 1e-4, 0.1)
    x = torch.randint(0, tl.VOCAB, (B, 513), device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        tl.token_nll(model, x[:, :-1], x[:, 1:], grad=True).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.reset_peak_memory_stats()
    dt = timeit(step)
    res["train"] = dict(batch=B, tok_s=B * 512 / dt, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    del opt
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.eval()
    res["prefill"] = {}
    for T in ctxs:
        bs = max(1, prefill_tok // T)
        xi = torch.randint(0, tl.VOCAB, (bs, T), device=dev)

        @torch.no_grad()
        def fwd():
            tl.hidden(model, xi)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            dt = timeit(fwd, warm=3, rep=5)
            res["prefill"][str(T)] = dict(tok_s=bs * T / dt, peak_gb=torch.cuda.max_memory_allocated() / 1e9, batch=bs)
        except torch.OutOfMemoryError:
            res["prefill"][str(T)] = dict(oom=True, batch=bs)
            torch.cuda.empty_cache()
    print(json.dumps({k: v for k, v in res.items()}), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="lm_results/bench_eff.json")
    p.add_argument("--ctx", default="512,2048,8192")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--prefill-tok", type=int, default=16384)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ctxs = [int(c) for c in a.ctx.split(",")]
    out = dict(gpu=torch.cuda.get_device_name(), results={})
    for label in a.models.split(","):
        out["results"][label] = bench(MODELS[label], ctxs, B=a.batch, prefill_tok=a.prefill_tok)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
