"""Mechanistic probe of the key-distance-1 blind spot on assoc recall (32 pairs).

Distance 1 = the first query asks for the last pair (k_n v_n | q_1 = k_n). Trained h2 models miss
almost all of these while every other distance is ~100%. For a saved model this script reports, on the
fixed test set:
  1. what the model predicts at distance-1 queries (which pair's value, if any),
  2. per layer and head, which source positions the resonance readout draws on (score of source s at
     query t = Re(conj(q_t) . k_s . exp(L_t - L_s))), split by distance 1 vs the rest,
  3. write strength |k_s|^2 and step size dt by token role (key / value / first query / later query).

    python probe_d1.py --ckpt probe_ckpt/<run>.pt --model resonance_slow_h2_k8_robust
"""
import argparse
from collections import Counter

import torch

import models
from models import build_model
from tasks import TASKS
from train import TEST_SEED, assoc_distances


def capture(model, x):
    """Run the model and record (q, k, v, loglam) passed to the resonance scan by each layer."""
    rec, orig = [], models.chunked_resonance

    def spy(q, k, v, loglam, **kw):
        rec.append(dict(q=q.detach(), k=k.detach(), v=v.detach(), loglam=loglam.detach()))
        return orig(q, k, v, loglam, **kw)

    models.chunked_resonance = spy
    try:
        with torch.no_grad():
            logits = model(x)
    finally:
        models.chunked_resonance = orig
    return logits, rec


def scores(r):
    """score[b, t, s, h] = Re(conj(q_t) . k_s . exp(L_t - L_s)) for s <= t, else 0."""
    q, k, ll = r["q"], r["k"], r["loglam"]
    L = torch.cumsum(ll, dim=1)
    T = q.shape[1]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))[None, :, :, None, None]
    diff = L[:, :, None] - L[:, None, :]
    D = torch.exp(torch.where(mask, diff, torch.zeros_like(diff))) * mask
    return torch.einsum("bthf,bshf,btshf->btsh", q.conj(), k, D).real


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    fn, vocab, length_key = TASKS["assoc"]
    x, y = fn(a.n, torch.Generator().manual_seed(TEST_SEED), **{length_key: a.pairs})
    model = build_model(a.model, vocab, d=64, n_layers=2, max_len=x.shape[1]).to(a.device)
    model.load_state_dict(torch.load(a.ckpt, map_location=a.device))
    model.eval()
    x, y = x.to(a.device), y.to(a.device)
    logits, rec = capture(model, x)
    n_ctx = 2 * a.pairs
    pred = logits.argmax(-1)[:, n_ctx:]
    ans = y[:, n_ctx:]
    dist = assoc_distances(x, y)                                         # (B, n_queries)
    d1 = dist == 1
    print(f"{a.model}  {a.ckpt}")
    print(f"accuracy: all {(pred == ans).float().mean():.4f} | distance 1: {(pred == ans)[d1].float().mean():.4f} "
          f"(n={int(d1.sum())}) | distance>=3: {(pred == ans)[dist >= 3].float().mean():.4f}")

    # 1. What is predicted at distance-1 queries?
    vals = x[:, 1:n_ctx:2]                                               # (B, n_pairs) value tokens
    keys = x[:, 0:n_ctx:2]
    kinds = Counter()
    for b, j in d1.nonzero().tolist():
        pv = pred[b, j].item()
        hit = (vals[b] == pv).nonzero().flatten().tolist()
        if pv == ans[b, j].item():
            kinds["correct (pair n)"] += 1
        elif hit:
            kinds[f"value of pair n-{a.pairs - 1 - hit[-1]}"] += 1
        elif (keys[b] == pv).any():
            kinds["a key token"] += 1
        else:
            kinds["other token"] += 1
    print("\n1. prediction at distance-1 queries:", dict(kinds.most_common(8)))

    # 2./3. Per layer: readout sources and write strength by role.
    B, T = x.shape
    q_pos = torch.arange(n_ctx, T, device=x.device)
    pair_idx = (keys[:, None, :] == x[:, n_ctx:, None]).float().argmax(-1)  # (B, n_queries)
    role = torch.full((B, T), 0, device=x.device)                       # 0 key, 1 value, 2 first query, 3 later query
    role[:, 1:n_ctx:2] = 1
    role[:, n_ctx] = 2
    role[:, n_ctx + 1:] = 3
    names = ["key", "value", "first query", "later query"]
    for li, r in enumerate(rec):
        S = scores(r)                                                    # (B, T, T, H)
        H = S.shape[-1]
        print(f"\n== layer {li}")
        kk = (r["k"].abs() ** 2).sum(-1)                                 # (B, T, H) write strength
        dt = -r["loglam"].real[..., 0]                                  # dt * damp, mode 0
        for ri, nm in enumerate(names):
            m = role == ri
            if nm == "first query":
                for lab, mm in (("first query, d=1", m & torch.zeros_like(m).index_put_(
                        (torch.arange(B, device=x.device), torch.full((B,), n_ctx, device=x.device)), d1[:, 0]).bool()),
                                ("first query, d>1", m & torch.zeros_like(m).index_put_(
                        (torch.arange(B, device=x.device), torch.full((B,), n_ctx, device=x.device)), ~d1[:, 0]).bool())):
                    if mm.any():
                        print(f"   {lab:18s} |k|^2 per head {[round(v, 3) for v in kk[mm].mean(0).tolist()]}"
                              f"  dt*damp {[round(v, 4) for v in dt[mm].mean(0).tolist()]}")
            else:
                print(f"   {nm:18s} |k|^2 per head {[round(v, 3) for v in kk[m].mean(0).tolist()]}"
                      f"  dt*damp {[round(v, 4) for v in dt[m].mean(0).tolist()]}")
        # Readout at query positions: score at offsets relative to the bound key position 2i.
        Sq = S[:, n_ctx:]                                                # (B, nq, T, H)
        kpos = 2 * pair_idx                                              # key position of the queried pair
        for lab, sel in (("d=1", d1), ("d>=3", dist >= 3)):
            bi, qi = sel.nonzero(as_tuple=True)
            if len(bi) == 0:
                continue
            rows = Sq[bi, qi]                                            # (N, T, H)
            kp = kpos[bi, qi]
            tq = q_pos[qi]
            out = {}
            for off, nm in ((0, "key 2i"), (1, "value 2i+1"), (2, "next 2i+2"), (3, "2i+3")):
                pos = (kp + off).clamp(max=T - 1)
                ok = pos <= tq
                v = rows[torch.arange(len(bi)), pos][ok]
                out[nm] = [round(t, 3) for t in v.mean(0).tolist()]
            self_s = rows[torch.arange(len(bi)), tq]
            out["self t"] = [round(t, 3) for t in self_s.mean(0).tolist()]
            # typical (median |score|) over all other context positions, as a noise floor
            ctx = rows[:, :n_ctx].abs().median(dim=1).values
            out["|other| median"] = [round(t, 3) for t in ctx.mean(0).tolist()]
            top = rows.abs().argmax(1) - kp[:, None]                     # (N, H) offset of the strongest source
            out["strongest-source offset (mode)"] = [Counter(top[:, h].tolist()).most_common(2) for h in range(H)]
            print(f"   readout at {lab} queries (per head):")
            for nm, v in out.items():
                print(f"      {nm:30s} {v}")


if __name__ == "__main__":
    main()
