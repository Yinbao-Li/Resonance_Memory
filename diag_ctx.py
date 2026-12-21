"""Context-truncation diagnostic: how much worse is each model when it may only see the last n tokens?

For N fixed target positions p of the validation split, the model reads x[p-n+1 .. p] and predicts x[p+1].
The input is right-padded to a multiple of PAD (causal models: padding after p cannot change the prediction at p).
Comparing ours / Mamba-3 as a function of n says where the gap opens:
  n = 1     only the current token (embedding, MLP, conv self-tap, D skip): no sequence mixing at all
  n = 2..8  near field (local syntax, sub-word completion)
  n >= 16   addressing / memory

    python diag_ctx.py   # -> lm_results/diag_ctx.json and a table
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train_lm as tl

CK = "lm_ckpt_diag"
MODELS = {
    "ours": ("resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer",
             "lm_resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer_d768_l12_h12_lm_data_fineweb_lr0.003_tok300M_s0.pt"),
    "mamba3": ("mamba3", "lm_mamba3_d768_l12_h12_lm_data_fineweb_lr0.0015_tok300M_s0.pt"),
}
if os.environ.get("DIAG_OURS") == "dskip_lr1.5e-3":   # the LR-corrected control (D skip only, LR 1.5e-3)
    MODELS["ours"] = ("resonance_slow_h2_k12_robust_cv2_rf_dskip",
                      "lm_resonance_slow_h2_k12_robust_cv2_rf_dskip_d768_l12_h12_lm_data_fineweb_lr0.0015_tok300M_s0.pt")
TAG = os.environ.get("DIAG_OURS", "")
NS = [int(v) for v in os.environ.get("DIAG_NS", "1,2,3,4,6,8,12,16,32,64,128,256,512").split(",")]
N, PAD, TOKB = int(os.environ.get("DIAG_N", 4096)), 128, 16384


def word_start_table():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
    except Exception as e:  # noqa: BLE001
        print("no tokenizer, skipping word-start split:", e)
        return None
    ws = np.zeros(tl.VOCAB, dtype=bool)
    for i in range(tl.VOCAB):
        s = enc.decode_single_token_bytes(i)
        ws[i] = len(s) == 0 or s[:1] in (b" ", b"\n", b"\t") or not s[:1].isalnum()
    return ws


@torch.no_grad()
def run(name, ck, data, pos, dev):
    model = tl.make_model(name, 768, 12, 2048, 32, heads=12).to(dev)
    st = torch.load(os.path.join(CK, ck), map_location="cpu")
    model.load_state_dict(st["model"])
    print(name, "checkpoint step", st.get("step"), flush=True)
    del st
    for m in model.modules():
        if hasattr(m, "rf_compile"):
            m.rf_compile = False
    model.eval()
    y = torch.from_numpy(data[pos + 1].astype(np.int64)).to(dev)
    out = {}
    for n in NS:
        L = ((n + PAD - 1) // PAD) * PAD
        idx = pos[:, None] + np.arange(-n + 1, 1)[None, :]
        x = np.zeros((len(pos), L), dtype=np.int64)
        x[:, :n] = data[idx]
        x = torch.from_numpy(x).to(dev)
        bs = max(1, TOKB // L)
        nll = []
        for i in range(0, len(pos), bs):
            h = tl.hidden(model, x[i:i + bs])[:, n - 1]
            nll.append(F.cross_entropy(model.head(h.float()).float(), y[i:i + bs], reduction="none"))
        out[n] = torch.cat(nll).cpu().numpy()
        print(f"  n={n:4d}  ppl {math.exp(out[n].mean()):8.2f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    data = tl.load("valid", "lm_data_fineweb")
    rng = np.random.default_rng(0)
    pos = np.sort(rng.choice(np.arange(max(NS), len(data) - 2), N, replace=False))
    res = {k: run(n, c, data, pos, dev) for k, (n, c) in MODELS.items()}
    ws = word_start_table()
    y = data[pos + 1].astype(np.int64)
    # "recall" targets: bigram (x_p, x_{p+1}) occurred in the previous 512 tokens
    rec = np.array([any((data[p - 512:p] == data[p]) & (data[p - 511:p + 1] == data[p + 1])) for p in pos])
    groups = {"all": np.ones(N, bool), "recall512": rec, "other512": ~rec}
    if ws is not None:
        groups["word_start"] = ws[y] & ~rec
        groups["continuation"] = ~ws[y] & ~rec
    table = {}
    print(f"\n{'n':>5} | " + " | ".join(f"{g:>22}" for g in groups))
    print(f"{'':>5} | " + " | ".join(f"{'ours  m3   ratio':>22}" for _ in groups))
    for n in NS:
        row = {}
        for g, m in groups.items():
            a, b = math.exp(res["ours"][n][m].mean()), math.exp(res["mamba3"][n][m].mean())
            row[g] = (a, b, a / b)
        table[n] = row
        print(f"{n:>5} | " + " | ".join(f"{a:7.1f} {b:7.1f} {r:5.3f}" for a, b, r in row.values()))
    print("group sizes:", {g: int(m.sum()) for g, m in groups.items()})
    os.makedirs("lm_results", exist_ok=True)
    json.dump(dict(ns=NS, N=N, sizes={g: int(m.sum()) for g, m in groups.items()},
                   table={str(n): {g: list(v) for g, v in r.items()} for n, r in table.items()}),
              open(f"lm_results/diag_ctx_N{N}{TAG and '_' + TAG}.json", "w"), indent=1)
    np.savez(f"lm_results/diag_ctx_nll_N{N}{TAG and '_' + TAG}.npz", pos=pos, **{f"{k}_{n}": v[n] for k, v in res.items() for n in NS})


if __name__ == "__main__":
    sys.exit(main())
