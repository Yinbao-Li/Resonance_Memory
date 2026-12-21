"""Zero-shot downstream evaluation of the 124M FineWeb-Edu checkpoints (no lm-eval dependency; same prompt formats).

Recall-intensive (Arora et al. 2024, "Based"; data hazyresearch/based-{swde,fda,squad}):
    greedy generation of GEN tokens after the prompt; correct if the gold value occurs (case-insensitive) in the output.
    Prompts are left-truncated to the last P tokens (P in --ctx), so the question stays at the end.
    "in-ctx" = fraction of prompts whose truncated text still contains the answer (upper bound for any model).
Zero-shot (lm-eval-harness formats):
    LAMBADA (openai): acc = every token of " <last word>" is the greedy argmax; ppl of the last word.
    HellaSwag (acc_norm), PIQA (acc), ARC-Easy (acc, acc_norm): log-likelihood of each continuation.

    python eval_downstream.py --model <name> --ckpt <path> --out lm_results/downstream_<tag>.json
"""
import argparse
import ast
import json
import math
import os
import re
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn.functional as F

import models
import train_lm as tl

# bf16 autocast for every model (same regime as the baselines); the resonance layer builds complex waves, which
# torch.complex refuses in bf16, so its q/k projections are cast to float32 before forming the waves.
_wave = models.ResonanceLayer._wave
models.ResonanceLayer._wave = lambda self, lin, x: _wave(self, lambda t: lin(t).float(), x)

DATA = "eval_data"
ENC = tiktoken.get_encoding("gpt2")
EOT = ENC.eot_token
PAD = 128


def enc(s):
    return ENC.encode(s, allowed_special=set())


def rows(name):
    return pq.read_table(os.path.join(DATA, name + ".parquet")).to_pylist()


class LM:
    def __init__(self, name, ckpt, dev, tokb):
        self.model = tl.make_model(name, 768, 12, 8192, 32, heads=12).to(dev)
        st = torch.load(ckpt, map_location="cpu")
        self.model.load_state_dict(st["model"])
        self.step = st.get("step")
        del st
        for m in self.model.modules():
            if hasattr(m, "rf_compile"):
                m.rf_compile = False
        self.model.eval()
        self.dev, self.tokb = dev, tokb

    @torch.no_grad()
    def _forward(self, batch):
        """Right-padded batch forward (causal: padding never changes the hidden state at earlier positions)."""
        L = max(len(s) for s in batch)
        L = ((L + PAD - 1) // PAD) * PAD
        x = torch.full((len(batch), L), EOT, dtype=torch.long)
        for i, s in enumerate(batch):
            x[i, :len(s)] = torch.tensor(s)
        with torch.autocast("cuda", torch.bfloat16):
            h = tl.hidden(self.model, x.to(self.dev))
        return h

    def batches(self, seqs):
        order = np.argsort([-len(s) for s in seqs])
        i = 0
        while i < len(order):
            L = ((len(seqs[order[i]]) + PAD - 1) // PAD) * PAD
            bs = max(1, self.tokb // L)
            yield order[i:i + bs]
            i += bs

    @torch.no_grad()
    def loglik(self, pairs):
        """pairs: list of (context tokens, continuation tokens) -> (sum logprob, all-greedy) per pair."""
        seqs = [c + t for c, t in pairs]
        out = [None] * len(pairs)
        for idx in self.batches(seqs):
            h = self._forward([seqs[j] for j in idx])
            for r, j in enumerate(idx):
                c, t = pairs[j]
                pos = torch.arange(len(c) - 1, len(c) + len(t) - 1, device=self.dev)
                lp = F.log_softmax(self.model.head(h[r, pos].float()).float(), -1)
                tt = torch.tensor(t, device=self.dev)
                out[j] = (lp.gather(1, tt[:, None]).sum().item(), bool((lp.argmax(-1) == tt).all()))
        return out

    @torch.no_grad()
    def generate(self, prompts, n):
        seqs = [list(p) for p in prompts]
        gen = [[] for _ in prompts]
        for idx in self.batches(seqs):
            cur = [list(seqs[j]) for j in idx]
            for _ in range(n):
                h = self._forward(cur)
                last = torch.stack([h[r, len(s) - 1] for r, s in enumerate(cur)])
                nxt = self.model.head(last.float()).argmax(-1).tolist()
                for r, t in enumerate(nxt):
                    cur[r].append(t)
            for r, j in enumerate(idx):
                gen[j] = cur[r][len(seqs[j]):]
        return gen


def recall_task(lm, name, ctxs, gen_n, limit):
    data = rows(name)[:limit] if limit else rows(name)
    res = {}
    for P in ctxs:
        prompts, inctx = [], []
        for r in data:
            toks = enc(r["text"])[-P:]
            prompts.append(toks)
            inctx.append(r["value"].strip().lower() in ENC.decode(toks).lower())
        gens = lm.generate(prompts, gen_n)
        hit = []
        for r, g in zip(data, gens):
            txt = ENC.decode([t for t in g if t != EOT]).lower()
            hit.append(r["value"].strip().lower() in txt)
        res[str(P)] = dict(acc=float(np.mean(hit)), in_ctx=float(np.mean(inctx)),
                           acc_given_in_ctx=float(np.mean([h for h, c in zip(hit, inctx) if c])) if any(inctx) else None,
                           n=len(data))
        print(f"  {name:6s} P={P:5d} acc {res[str(P)]['acc']:.3f}  in-ctx {res[str(P)]['in_ctx']:.3f}", flush=True)
    return res


def lambada(lm, limit):
    data = rows("lambada")[:limit] if limit else rows("lambada")
    pairs = []
    for r in data:
        ctx, word = r["text"].rsplit(" ", 1)
        pairs.append((enc(ctx), enc(" " + word)))
    out = lm.loglik(pairs)
    acc = float(np.mean([g for _, g in out]))
    ppl = math.exp(-np.mean([lp for lp, _ in out]))
    print(f"  lambada acc {acc:.3f} ppl {ppl:.1f}", flush=True)
    return dict(acc=acc, ppl=ppl, n=len(data))


def hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub("\\[.*?\\]", "", t)
    return t.replace("  ", " ")


def multiple_choice(lm, items, tag):
    """items: list of (context str, [continuation strs], gold index)."""
    pairs, owner = [], []
    for i, (c, conts, _) in enumerate(items):
        ct = enc(c)
        for k, s in enumerate(conts):
            pairs.append((ct, enc(s)))
            owner.append((i, k, len(s)))
    out = lm.loglik(pairs)
    scores = [[None] * len(it[1]) for it in items]
    norm = [[None] * len(it[1]) for it in items]
    for (i, k, nch), (lp, _) in zip(owner, out):
        scores[i][k], norm[i][k] = lp, lp / max(1, nch)
    acc = float(np.mean([int(np.argmax(s)) == it[2] for s, it in zip(scores, items)]))
    accn = float(np.mean([int(np.argmax(s)) == it[2] for s, it in zip(norm, items)]))
    print(f"  {tag:9s} acc {acc:.3f} acc_norm {accn:.3f}", flush=True)
    return dict(acc=acc, acc_norm=accn, n=len(items))


def hellaswag(lm, limit):
    data = rows("hellaswag")[:limit] if limit else rows("hellaswag")
    items = []
    for r in data:
        ends = r["endings"] if isinstance(r["endings"], list) else ast.literal_eval(r["endings"])
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        items.append((hs_pre(r["activity_label"] + ": " + ctx), [" " + hs_pre(e) for e in ends], int(r["label"])))
    return multiple_choice(lm, items, "hellaswag")


def piqa(lm, limit):
    data = rows("piqa")[:limit] if limit else rows("piqa")
    items = [(f"Question: {r['goal']}\nAnswer:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"])) for r in data]
    return multiple_choice(lm, items, "piqa")


def arc_easy(lm, limit):
    data = rows("arc_easy")[:limit] if limit else rows("arc_easy")
    items = []
    for r in data:
        ch = r["choices"] if isinstance(r["choices"], dict) else ast.literal_eval(r["choices"])
        labels = list(ch["label"])
        if r["answerKey"] not in labels:
            continue
        items.append((f"Question: {r['question']}\nAnswer:", [" " + t for t in ch["text"]], labels.index(r["answerKey"])))
    return multiple_choice(lm, items, "arc_easy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ctx", default="512,1024,2048")
    p.add_argument("--gen", type=int, default=24)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tokb", type=int, default=32768)
    p.add_argument("--tasks", default="swde,fda,squad,lambada,hellaswag,piqa,arc_easy")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    lm = LM(a.model, a.ckpt, "cuda", a.tokb)
    print(a.model, "step", lm.step, flush=True)
    ctxs = [int(c) for c in a.ctx.split(",")]
    res = dict(model=a.model, ckpt=os.path.basename(a.ckpt), step=lm.step, gen=a.gen, limit=a.limit)
    for t in a.tasks.split(","):
        if t in ("swde", "fda", "squad"):
            res[t] = recall_task(lm, t, ctxs, a.gen, a.limit)
        else:
            res[t] = globals()[t](lm, a.limit)
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out, f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
