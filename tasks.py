"""Synthetic tasks that probe memory and content-based retrieval.

Each generator returns (x, y): LongTensors of shape (batch, T). y is IGNORE except at the
positions the model is scored on.
"""
import torch

IGNORE = -100


def assoc_recall(batch, gen, n_pairs=16, n_queries=8, n_keys=64, n_vals=64):
    """k1 v1 k2 v2 ... kn vn q1 ... qm -> at each query, output the value bound to that key."""
    assert n_pairs <= n_keys
    keys = torch.stack([torch.randperm(n_keys, generator=gen)[:n_pairs] for _ in range(batch)])
    vals = torch.randint(n_keys, n_keys + n_vals, (batch, n_pairs), generator=gen)
    qi = torch.randint(0, n_pairs, (batch, n_queries), generator=gen)
    queries, answers = keys.gather(1, qi), vals.gather(1, qi)
    ctx = torch.stack([keys, vals], dim=-1).reshape(batch, 2 * n_pairs)
    x = torch.cat([ctx, queries], dim=1)
    y = torch.full_like(x, IGNORE)
    y[:, 2 * n_pairs:] = answers
    return x, y


def selective_copy(batch, gen, seq_len=64, n_tokens=8, n_data=16):
    """Data tokens scattered among blanks (0); after the separator (1), output them in order."""
    data = torch.randint(2, n_data + 2, (batch, n_tokens), generator=gen)
    pos = torch.rand(batch, seq_len, generator=gen).argsort(dim=1)[:, :n_tokens].sort(dim=1).values
    ctx = torch.zeros(batch, seq_len, dtype=torch.long).scatter_(1, pos, data)
    tail = torch.zeros(batch, n_tokens, dtype=torch.long)
    tail[:, 0] = 1
    x = torch.cat([ctx, tail], dim=1)
    y = torch.full_like(x, IGNORE)
    y[:, seq_len:] = data
    return x, y


def induction(batch, gen, seq_len=64, n_data=16):
    """... TRIG b ... TRIG -> output b (the token that followed the trigger earlier)."""
    trig = n_data
    x = torch.randint(0, n_data, (batch, seq_len), generator=gen)
    p = torch.randint(0, seq_len - 2, (batch,), generator=gen)
    rows = torch.arange(batch)
    x[rows, p] = trig
    target = x[rows, p + 1].clone()
    x[:, -1] = trig
    y = torch.full_like(x, IGNORE)
    y[:, -1] = target
    return x, y


def lag_recall(batch, gen, n_data=32, n_queries=8, n_vocab=16):
    """Position-addressed control: d_1 ... d_N L_1 ... L_m -> at query t, output the token L_t steps back.

    Data tokens are random, so content cannot identify the answer; only its distance can. Lag token
    for lag L is n_vocab + L, with L in [m, N] so the answer always lies in the data part.
    """
    data = torch.randint(0, n_vocab, (batch, n_data), generator=gen)
    lags = torch.randint(n_queries, n_data + 1, (batch, n_queries), generator=gen)
    t = n_data + torch.arange(n_queries)
    answers = data.gather(1, t - lags)
    x = torch.cat([data, n_vocab + lags], dim=1)
    y = torch.full_like(x, IGNORE)
    y[:, n_data:] = answers
    return x, y


# name -> (generator, vocab size, kwarg that `--length` overrides)
TASKS = {
    "lag": (lag_recall, 16 + 65, "n_data"),
    "assoc": (assoc_recall, 128, "n_pairs"),
    "copy": (selective_copy, 18, "seq_len"),
    "induction": (induction, 17, "seq_len"),
}
