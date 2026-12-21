"""Memory horizon of trained 124M recurrent LMs, measured on validation text.

For every recurrent layer and head we record the per-token log decay r_t of the state (selective: depends on
the token) on 8192-token validation windows, and the retention of an item written at s and read D tokens
later, R(D) = exp(-(r_{s+1} + ... + r_{s+D})), as the median over write positions s.
  ResoMemo : r = dt_t * damp_h       (base modes; harmonic products decay at the sum, i.e. twice as fast)
  Mamba-3  : r = -dt_t * A_t
  GDN      : r = softplus(dt_t) * exp(log_A)   (the delta-rule erase is not included)
Output: per head the median retention at each D, and the fraction of heads with R(D) >= 0.1 and >= 0.5.

    python decay_horizon.py --model <name> --ckpt <path> --out lm_results/horizon_<tag>.json
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

import models
import train_lm as tl

DIST = [64, 128, 256, 384, 512, 768, 1024, 2048, 4096]


def rate(layer, x):
    xn = layer.norm(x)
    T = x.shape[1]
    if isinstance(layer, models.ResonanceLayer):
        xc = layer.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        dt = F.softplus(layer.dt_proj(xc))                                    # (B, T, H)
        return dt * torch.exp(layer.log_damp)[:, 0]
    if isinstance(layer, models.Mamba3Layer):
        u_dt, u_A, _ = layer.dd(xn).view(*x.shape[:2], layer.H, 3).unbind(-1)
        dt = F.softplus(u_dt + layer.dt_bias)
        A = -torch.where(u_A >= 0, 1 + u_A, 1 / (1 - u_A.clamp(max=0))).clamp_min(1e-4)
        return -dt * A
    if isinstance(layer, models.LinearAttnLayer) and layer.kind == "gdn":
        xc = layer.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        return F.softplus(layer.dt_proj(xc)) * torch.exp(layer.log_A)
    return None


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="lm_data_fineweb")
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--T", type=int, default=8192)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = tl.make_model(a.model, 768, 12, a.T, 32, heads=12).cuda()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["model"])
    for m in model.modules():
        if hasattr(m, "rf_compile"):
            m.rf_compile = False
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, (models.ResonanceLayer, models.Mamba3Layer,
                                                             models.LinearAttnLayer))]
    rates = {i: [] for i in range(len(layers))}
    hooks = [L.register_forward_pre_hook(lambda mod, inp, i=i: rates[i].append(rate(mod, inp[0]).float().cpu()))
             for i, L in enumerate(layers)]
    data = tl.load("valid", a.data_dir)
    for w in range(a.windows):
        x = torch.from_numpy(data[w * a.T:(w + 1) * a.T].astype(np.int64))[None].cuda()
        tl.hidden(model, x)
    for h in hooks:
        h.remove()
    heads = []                                   # per (layer, head): median retention at each D
    for i in range(len(layers)):
        r = torch.cat(rates[i], 0)               # (W, T, H)
        C = torch.cat([torch.zeros_like(r[:, :1]), r.cumsum(1)], 1)
        for hh in range(r.shape[-1]):
            row = {}
            for D in DIST:
                ret = torch.exp(-(C[:, D:, hh] - C[:, :-D, hh]))
                row[str(D)] = float(ret.median())
            heads.append(dict(layer=i, head=hh, mean_rate=float(r[..., hh].mean()), ret=row))
    frac = {str(D): dict(ge_0p1=float(np.mean([h["ret"][str(D)] >= 0.1 for h in heads])),
                         ge_0p5=float(np.mean([h["ret"][str(D)] >= 0.5 for h in heads]))) for D in DIST}
    json.dump(dict(model=a.model, heads=heads, frac=frac), open(a.out, "w"), indent=1)
    print(a.model)
    for D in DIST:
        print(f"  D={D:5d}  heads with retention >=0.1: {frac[str(D)]['ge_0p1']:.2f}   >=0.5: {frac[str(D)]['ge_0p5']:.2f}")


if __name__ == "__main__":
    main()
