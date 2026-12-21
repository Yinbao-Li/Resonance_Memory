"""Long-context recall of the 124M checkpoints (no training): copy a passage seen D tokens earlier.

Test "copy"  : [S, F_D, S]       S = 32 validation tokens, F_D = D unrelated validation tokens.
Test "multi" : [S_1..S_16, F_D, S_pi(1)..S_pi(16)]   16 passages of 16 tokens, recalled in shuffled order.
Scored on the second occurrence, excluding each passage's first token (the cue): mean NLL -> ppl, and
copy accuracy (greedy argmax = the original next token). Control ("ctl"): the same sequence with the recalled
passages replaced by fresh ones that never occurred, i.e. the same position and preceding text without anything
to recall. Recall gain = ppl(ctl) / ppl(rec). "ref": the first occurrence (start of the sequence). Trained context is 512, so D > 512 tests whether the memory holds beyond it.
fp32 + TF32 (training numerics).

    python eval_longrecall.py --model <name> --ckpt <path> --out lm_results/longrecall_<tag>.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import train_lm as tl

DIST = [64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192]


def build(test, rng, data, D):
    """Returns recall tokens, control tokens (fresh final passages), scored positions of the final passages, and of
    the first passages (reference)."""
    n, L = (1, 32) if test == "copy" else (16, 16)
    N = len(data)
    segs = [data[i:i + L].astype(np.int64).tolist() for i in rng.integers(0, N - L, n)]
    j = int(rng.integers(0, N - D))
    fill = data[j:j + D].astype(np.int64).tolist()
    fresh = [data[i:i + L].astype(np.int64).tolist() for i in rng.integers(0, N - L, n)]
    order = rng.permutation(n) if n > 1 else np.arange(1)
    toks, ref, rec = [], [], []
    for s in segs:
        ref += [len(toks) + k for k in range(L - 1)]        # input position whose target is s[k+1]
        toks += s
    toks += fill
    ctl = list(toks)
    for i in order:
        rec += [len(toks) + k for k in range(L - 1)]
        toks += segs[i]
        ctl += fresh[i]
    return toks, ctl, rec, ref


@torch.no_grad()
def run(model, test, D, trials, tokb, data, seed, dev):
    rng = np.random.default_rng(seed + D)
    items = [build(test, rng, data, D) for _ in range(trials)]
    T = len(items[0][0])
    bs = max(1, tokb // T)
    acc = dict(rec=[0.0, 0, 0], ctl=[0.0, 0, 0], ref=[0.0, 0, 0])
    for b in range(0, trials, bs):
        chunk = items[b:b + bs]
        for which, idx in (("rec", 0), ("ctl", 1)):
            x = torch.tensor([it[idx] for it in chunk], device=dev)
            h = tl.hidden(model, x[:, :-1])
            for r, it in enumerate(chunk):
                for name, pos in ((which, it[2]),) + ((("ref", it[3]),) if which == "rec" else ()):
                    p = torch.tensor(pos, device=dev)
                    logits = model.head(h[r, p]).float()
                    y = x[r, p + 1]
                    acc[name][0] += F.cross_entropy(logits, y, reduction="sum").item()
                    acc[name][1] += (logits.argmax(-1) == y).sum().item()
                    acc[name][2] += len(pos)
    out = {k: dict(ppl=math.exp(v[0] / v[2]), acc=v[1] / v[2], n=v[2]) for k, v in acc.items()}
    out["gain"] = out["ctl"]["ppl"] / out["rec"]["ppl"]
    print(f"  {test:5s} D={D:5d}  recall ppl {out['rec']['ppl']:8.3f} acc {out['rec']['acc']:.3f}   "
          f"control ppl {out['ctl']['ppl']:7.1f} acc {out['ctl']['acc']:.3f}   gain {out['gain']:6.2f}x", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--d", type=int, default=768)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--data-dir", default="lm_data_fineweb")
    p.add_argument("--dist", default=",".join(map(str, DIST)))
    p.add_argument("--trials", type=int, default=256)
    p.add_argument("--trials-multi", type=int, default=64)
    p.add_argument("--tokb", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    dist = [int(v) for v in a.dist.split(",")]
    model = tl.make_model(a.model, a.d, a.layers, max(dist) + 1024, 32, heads=a.heads).to(dev)
    st = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(st["model"])
    for m in model.modules():
        if hasattr(m, "rf_compile"):
            m.rf_compile = False
    model.eval()
    data = tl.load("valid", a.data_dir)
    t0 = time.time()
    res = dict(model=a.model, ckpt=a.ckpt, step=st.get("step"), copy={}, multi={})
    del st
    print(a.model, "step", res["step"], flush=True)
    for D in dist:
        res["copy"][str(D)] = run(model, "copy", D, a.trials, a.tokb, data, a.seed, dev)
    for D in dist:
        res["multi"][str(D)] = run(model, "multi", D, a.trials_multi, a.tokb, data, a.seed, dev)
    res["seconds"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out, f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
