"""Causal test of the coherence split in a trained 124M ResoMemo: switch off the memory of selected heads
(write gate g = 0, so the head stores nothing; its D skip stays) and measure in-context recall (eval_longrecall.py
tests) and validation perplexity.

Head sets (from bandwidth_lm.py output): "coherent" = heads whose energy-weighted cos(phase drift) after 128 tokens
is >= 0.5; "random dispersive" = the same number of heads drawn from the rest (several draws).

    python ablate_heads.py --ckpt <path> --bw lm_results_local/bw_resomemo_s0.json --out <json>
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

import eval_longrecall as lr
import models
import train_lm as tl

R = "resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer"


@torch.no_grad()
def val_ppl(model, data, T=512, windows=16, dev="cpu"):
    nll, n = 0.0, 0
    for w in range(windows):
        x = torch.from_numpy(data[w * T:(w + 1) * T + 1].astype(np.int64))[None].to(dev)
        lg = model.head(tl.hidden(model, x[:, :-1])).float()                # as in eval_longrecall.py
        nll += F.cross_entropy(lg[0], x[0, 1:], reduction="sum").item()
        n += T
    return math.exp(nll / n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--only", default="", help="comma-separated set names to run (default all)")
    p.add_argument("--trials", type=int, default=64)
    p.add_argument("--trials-multi", type=int, default=32)
    p.add_argument("--dist", default="32,128,256")
    p.add_argument("--data-dir", default="lm_data_fineweb")
    a = p.parse_args()
    dev = "cpu"
    dist = [int(v) for v in a.dist.split(",")]
    model = tl.make_model(R, 768, 12, max(dist) + 1024, 32, heads=12)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    layers = [m for m in model.modules() if isinstance(m, models.ResonanceLayer)]
    for m in layers:
        m.rf_compile = False
    model.eval()
    heads = json.load(open(a.bw))["heads"]
    coh = [(h["layer"], h["head"]) for h in heads if h["coh"]["128"] >= 0.5]
    rest = [(h["layer"], h["head"]) for h in heads if h["coh"]["128"] < 0.5]
    rng = np.random.default_rng(0)
    sets = {"none": [], "coherent": coh}
    # energy-matched control: the dispersive heads with the largest write energy
    en = {(h["layer"], h["head"]): h["energy"] for h in heads}
    sets["top_energy_dispersive"] = sorted(rest, key=lambda lh: -en[lh])[:len(coh)]
    for d in range(a.draws):
        idx = rng.choice(len(rest), len(coh), replace=False)
        sets[f"random{d}"] = [rest[i] for i in idx]

    off = {"heads": set()}
    cur = {"i": None}
    orig = models.rotframe_resonance_real

    def spy(qb, kb, g, v, dt, a_, omega, **kw):
        hs = [h for (l, h) in off["heads"] if l == cur["i"]]
        if hs:
            g = g.clone()
            g[..., hs] = 0.0
        return orig(qb, kb, g, v, dt, a_, omega, **kw)

    for i, L in enumerate(layers):
        L.register_forward_pre_hook(lambda mod, inp, i=i: cur.__setitem__("i", i))
    models.rotframe_resonance_real = spy
    data = tl.load("valid", a.data_dir)
    res = dict(ckpt=a.ckpt, n_coherent=len(coh), coherent=coh, sets={})
    if a.only:
        sets = {k: v for k, v in sets.items() if k in a.only.split(",")}
    for name, hs in sets.items():
        off["heads"] = set(map(tuple, hs))
        print(f"== {name}: {len(hs)} heads off", flush=True)
        r = dict(heads=hs, copy={}, multi={})
        for D in dist:
            r["copy"][str(D)] = lr.run(model, "copy", D, a.trials, 8192, data, 0, dev)
        r["multi"]["128"] = lr.run(model, "multi", 128, a.trials_multi, 8192, data, 0, dev)
        r["val_ppl"] = val_ppl(model, data, dev=dev)
        print(f"   val ppl (16 x 512 tokens) {r['val_ppl']:.2f}", flush=True)
        res["sets"][name] = r
    models.rotframe_resonance_real = orig
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
