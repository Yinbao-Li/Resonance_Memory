"""Where do trained 124M language models put their key energy in rotation rate? (coherence bound, Thm 3.2)

For every recurrent layer and head we record, on validation windows of the training length, the write energy of
each state feature and its rotation per token, and report W(pi/L): the fraction of write energy whose rotation per
token is below pi/L, i.e. that stays inside the sufficient condition of Thm 3.2(a) for lags up to L.
  ResoMemo : features = K base modes (rotation dt*Omega_k) and harmonic products (dt*(Omega_i+Omega_j)),
             energy g_t^2 |phi(k_t)_f|^2 (phi: harmonic map incl. its weights, g: write gate).
  Mamba-3  : features = state dims of B~; the rotated half in RoPE pairs (rotation dt*pi*|tanh theta_i|), the other
             half not rotated (rotation 0); energy (lam_t dt_t)^2 B~_{t,f}^2 (the gamma write; the trapezoid's
             beta term writes the previous token with the same features and is left out).
Rotation is folded to [0, pi] (mod 2 pi). Damping is ignored, as in the theorem.

    python bandwidth_lm.py --model <name> --ckpt <path> --out <json> [--device cpu]
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

import models
import train_lm as tl

LAGS = [16, 32, 64, 128, 256, 512]
DRIFT = [16, 64, 128, 256]


def fold(r):
    return torch.abs(torch.remainder(r + math.pi, 2 * math.pi) - math.pi)


def head_stats(e, r):
    """e, r: (N, H, F) energy and rotation per token. Returns per head W(pi/L) for each L and B90."""
    E = e.sum(0)                                                     # (H, F) total energy per feature
    out = []
    for h in range(e.shape[1]):
        eh, rh = e[:, h].flatten(), r[:, h].flatten()
        tot = eh.sum()
        W = {str(L): float(eh[rh < math.pi / L].sum() / tot) for L in LAGS}
        order = torch.argsort(rh)
        cum = torch.cumsum(eh[order], 0) / tot
        b90 = float(rh[order][int((cum >= 0.9).nonzero()[0])])
        wmean = float((eh * rh).sum() / tot)
        out.append(dict(W=W, b90=b90, mean_rot=wmean, energy=float(tot), n_feat=int(E.shape[1])))
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="lm_data_fineweb")
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--T", type=int, default=512)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.manual_seed(0)
    model = tl.make_model(a.model, 768, 12, a.T, 32, heads=12).to(a.device)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    for m in model.modules():
        if hasattr(m, "rf_compile"):
            m.rf_compile = False
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, (models.ResonanceLayer, models.Mamba3Layer))]
    rec = {i: [] for i in range(len(layers))}
    acc = {i: [] for i in range(len(layers))}                              # per window: (e, accumulated phase)
    cur = {"i": None}

    orig = models.rotframe_resonance_real

    def spy(qb, kb, g, v, dt, a_, omega, harm=None, **kw):                 # ResoMemo write path
        feats = [kb]
        Om = [omega.expand(kb.shape[-2:])]                                  # (H, K)
        if harm is not None:
            iu, ju, pw = harm
            feats.append(kb[..., iu] * kb[..., ju] * pw)
            Om.append(omega[..., iu] + omega[..., ju])
        k = torch.cat(feats, -1)                                            # (B, T, H, F)
        Om = torch.cat(Om, -1)                                              # (H, F)
        e = (g[..., None] ** 2) * k.abs() ** 2
        r = fold(dt[..., None] * Om)
        ph = torch.cumsum(dt, 1)[..., None] * Om                            # accumulated phase (B, T, H, F)
        rec[cur["i"]].append((e.flatten(0, 1).float().cpu(), r.flatten(0, 1).float().cpu()))
        acc[cur["i"]].append((e[0].float().cpu(), ph[0].float().cpu()))
        return orig(qb, kb, g, v, dt, a_, omega, harm=harm, **kw)

    def pre(i):
        def hook(mod, inp):
            cur["i"] = i
            if isinstance(mod, models.Mamba3Layer):
                x = inp[0]
                B, T, _ = x.shape
                H, n = mod.H, mod.n
                xn = mod.norm(x)
                xc = xn if mod.conv is None else mod.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
                Bm = mod.B_norm(mod.Bp(xc))[:, :, None] + mod.B_bias           # (B, T, H, n)
                u_dt, _, u_l = mod.dd(xn).view(B, T, H, 3).unbind(-1)
                dt = F.softplus(u_dt + mod.dt_bias)
                gam = torch.sigmoid(u_l) * dt                                  # (B, T, H)
                na = mod.n_ang
                th = math.pi * torch.tanh(mod.theta(xn))                       # (B, T, na)
                e_rot = Bm[..., :na] ** 2 + Bm[..., na:2 * na] ** 2            # RoPE pairs (i, i + na)
                e_flat = Bm[..., 2 * na:] ** 2
                e = torch.cat([e_rot, e_flat], -1) * gam[..., None] ** 2
                r_rot = fold(dt[..., None] * th[:, :, None].abs())             # (B, T, H, na)
                r = torch.cat([r_rot, torch.zeros_like(e_flat)], -1)
                rec[i].append((e.flatten(0, 1).float().cpu(), r.flatten(0, 1).float().cpu()))
                ang = torch.cumsum(dt[..., None] * th[:, :, None], 1)          # (B, T, H, na) RoPE angle
                ph = torch.cat([ang, torch.zeros_like(e_flat)], -1)
                acc[i].append((e[0].float().cpu(), ph[0].float().cpu()))
        return hook

    hooks = [L.register_forward_pre_hook(pre(i)) for i, L in enumerate(layers)]
    models.rotframe_resonance_real = spy
    data = tl.load("valid", a.data_dir)
    try:
        for w in range(a.windows):
            x = torch.from_numpy(data[w * a.T:(w + 1) * a.T].astype(np.int64))[None].to(a.device)
            tl.hidden(model, x)
    finally:
        models.rotframe_resonance_real = orig
        for h in hooks:
            h.remove()
    heads = []
    for i in range(len(layers)):
        e = torch.cat([t[0] for t in rec[i]], 0)
        r = torch.cat([t[1] for t in rec[i]], 0)
        for hh, st in enumerate(head_stats(e, r)):
            heads.append(dict(layer=i, head=hh, **st))
    # Coherence after D tokens: energy-weighted mean cos(phase drift between write s and read s + D), and the
    # energy share whose drift stays below pi/2. This is what Thm 3.2 bounds when the clock is selective.
    for i in range(len(layers)):
        num = {D: 0.0 for D in DRIFT}; inb = {D: 0.0 for D in DRIFT}; den = {D: 0.0 for D in DRIFT}
        nh = acc[i][0][0].shape[1]
        num = {D: torch.zeros(nh) for D in DRIFT}; inb = {D: torch.zeros(nh) for D in DRIFT}
        den = {D: torch.zeros(nh) for D in DRIFT}
        for e, ph in acc[i]:                                                 # e, ph: (T, H, F)
            for D in DRIFT:
                d = ph[D:] - ph[:-D]
                ee = e[:-D]
                num[D] += (ee * torch.cos(d)).sum((0, 2))
                inb[D] += (ee * (fold(d) < math.pi / 2)).sum((0, 2))
                den[D] += ee.sum((0, 2))
        for hh in range(nh):
            h = next(x for x in heads if x["layer"] == i and x["head"] == hh)
            h["coh"] = {str(D): float(num[D][hh] / den[D][hh]) for D in DRIFT}
            h["inband"] = {str(D): float(inb[D][hh] / den[D][hh]) for D in DRIFT}
    summ = {str(L): float(np.mean([h["W"][str(L)] for h in heads])) for L in LAGS}
    coh = {str(D): float(np.mean([h["coh"][str(D)] for h in heads])) for D in DRIFT}
    inband = {str(D): float(np.mean([h["inband"][str(D)] for h in heads])) for D in DRIFT}
    json.dump(dict(model=a.model, ckpt=a.ckpt, heads=heads, mean_W=summ, mean_coh=coh, mean_inband=inband,
                   mean_b90=float(np.mean([h["b90"] for h in heads]))), open(a.out, "w"), indent=1)
    print(a.model, "features/head", heads[0]["n_feat"])
    print("  mean over heads, W(pi/L) = energy share with rotation < pi/L:")
    print("   ", "  ".join(f"L={L}: {summ[str(L)]:.3f}" for L in LAGS))
    for L in (128, 512):
        frac = np.mean([h["W"][str(L)] >= 0.5 for h in heads])
        print(f"  heads with W(pi/{L}) >= 0.5: {frac:.2f}")
    print("  after D tokens, mean cos(drift):", "  ".join(f"D={D}: {coh[str(D)]:.3f}" for D in DRIFT))
    print("  after D tokens, share |drift|<pi/2:", "  ".join(f"D={D}: {inband[str(D)]:.3f}" for D in DRIFT))
    print(f"  median B90 (rad/token): {np.median([h['b90'] for h in heads]):.4f}")


if __name__ == "__main__":
    main()
