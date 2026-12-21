"""Downstream recall probes on a trained language-model checkpoint.

    python eval_recall.py --ckpt lm_ckpt/<run>.pt --model <name> --d 384 --layers 6

Passkey: a 5-digit key is hidden in filler text and must be generated after the query.
Phonebook: several name-number pairs are listed and one name is queried.
Both tasks score exact greedy generation of the target tokens.
"""
import argparse
import json
import os

import numpy as np
import tiktoken
import torch

from train_lm import make_model

HERE = os.path.dirname(os.path.abspath(__file__))
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def encode(enc, text):
    return enc.encode_ordinary(text)


@torch.no_grad()
def greedy(model, ids, n_new, device):
    x = torch.tensor(ids, dtype=torch.long, device=device)[None]
    out = []
    for _ in range(n_new):
        logits = model(x)[:, -1]
        nxt = int(logits.argmax(-1))
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    return out


@torch.no_grad()
def teacher_forced(model, prompt, target, device):
    """Token accuracy and mean NLL on the target, with the gold prefix supplied."""
    x = torch.tensor(prompt + target, dtype=torch.long, device=device)[None]
    logits = model(x)[0]
    hits = 0
    nll = 0.0
    for i, tok in enumerate(target):
        pos = len(prompt) + i - 1
        logp = torch.log_softmax(logits[pos].float(), dim=-1)
        nll += float(-logp[tok])
        hits += int(int(logits[pos].argmax()) == tok)
    return hits, len(target), nll


def passkey_example(enc, rng, n_filler_chars, depth):
    key = f"{int(rng.integers(10000, 99999))}"
    filler = (FILLER * ((n_filler_chars // len(FILLER)) + 2))[:n_filler_chars]
    cut = int(depth * len(filler))
    prompt = filler[:cut] + f" The pass key is {key}. " + filler[cut:] + " The pass key is"
    target = encode(enc, " " + key)
    return encode(enc, prompt), target, key


def phonebook_example(enc, rng, n_pairs):
    names = [f"person{idx}" for idx in rng.choice(200, size=n_pairs, replace=False)]
    nums = [f"{int(rng.integers(10000, 99999))}" for _ in range(n_pairs)]
    qi = int(rng.integers(0, n_pairs))
    lines = " ".join(f"{n} : {v}." for n, v in zip(names, nums))
    prompt = lines + f" {names[qi]} :"
    target = encode(enc, " " + nums[qi])
    return encode(enc, prompt), target


def score(model, enc, device, maker, n, ctx):
    ok = 0
    attempted = 0
    tf_hits = tf_tok = 0
    nll = 0.0
    for i in range(n):
        prompt, target = maker(i)[:2]
        if len(prompt) + len(target) > ctx:
            continue
        pred = greedy(model, prompt, len(target), device)
        hits, ntok, loss = teacher_forced(model, prompt, target, device)
        attempted += 1
        ok += int(pred == target)
        tf_hits += hits
        tf_tok += ntok
        nll += loss
    return dict(acc=ok / max(attempted, 1), tf_acc=tf_hits / max(tf_tok, 1),
                nll=nll / max(tf_tok, 1), n=attempted, skipped=n - attempted)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    model = make_model(a.model, a.d, a.layers, a.ctx, a.chunk, a.heads).to(a.device)
    ck = torch.load(a.ckpt, map_location=a.device)
    model.load_state_dict(ck["model"])
    model.eval()

    rng = np.random.default_rng(a.seed)
    results = {"ckpt": a.ckpt, "model": a.model, "d": a.d, "layers": a.layers, "heads": a.heads}
    for length in (256, 512, 1024, 2048):
        def maker(i, length=length):
            local = np.random.default_rng(a.seed + 1000 * length + i)
            depth = float(local.random())
            return passkey_example(enc, local, max(32, length - 32), depth)
        results[f"passkey_{length}"] = score(model, enc, a.device, maker, a.n, a.ctx)
        print(f"passkey {length}: {results[f'passkey_{length}']}", flush=True)
    for pairs in (4, 8, 16, 32):
        def maker(i, pairs=pairs):
            local = np.random.default_rng(a.seed + 17 * pairs + i)
            return phonebook_example(enc, local, pairs)
        results[f"phonebook_{pairs}"] = score(model, enc, a.device, maker, a.n, a.ctx)
        print(f"phonebook {pairs}: {results[f'phonebook_{pairs}']}", flush=True)

    out = a.out or os.path.join(HERE, "lm_results", os.path.basename(a.ckpt).replace(".pt", "_recall.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
