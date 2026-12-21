"""Where does a trained resonance model put its key energy in frequency? (tiers 8g/8h "sv" runs)

The phase per step of feature f is Im(loglam_f) = dt * Omega_f. For each layer and head we report, over the
context tokens (where pairs are written):
  * mean dt (1 for fixed-dt models),
  * the energy-weighted rotation per step  Omega_eff = sum_f |k_f|^2 Im(loglam_f) / sum_f |k_f|^2,
  * the 90% energy bandwidth: smallest rotation rate below which 90% of the key energy sits,
and, for the head with the largest write energy in the last layer (the retrieval head), the product
bandwidth * max lag that the coherence bound (Prop. 3.2) requires to stay below pi.

    python measure_dt.py ckpt_dt/*.pt
"""
import re
import sys

import torch

from models import build_model
from probe_d1 import capture
from tasks import assoc_recall

VOCAB = 128  # assoc: 64 keys + 64 values


def stats(r, n_pairs):
    k, ll = r["k"][:, : 2 * n_pairs], r["loglam"][:, : 2 * n_pairs]       # (B, T, H, F)
    e = k.abs() ** 2
    rot = ll.imag.abs()
    eff = (e * rot).sum(-1) / e.sum(-1).clamp_min(1e-12)                  # (B, T, H)
    # 90% bandwidth per head: sort features by rotation, accumulate energy
    E = e.mean((0, 1))                                                    # (H, F)
    R = rot.mean((0, 1))                                                  # (H, F)
    bw = []
    for h in range(E.shape[0]):
        order = torch.argsort(R[h])
        cum = torch.cumsum(E[h][order], 0) / E[h].sum()
        bw.append(R[h][order][int((cum >= 0.9).nonzero()[0])].item())
    return eff.mean((0, 1)), torch.tensor(bw), e.sum(-1).mean((0, 1))


def main(paths):
    for p in sorted(paths):
        m = re.search(r"assoc_(resonance\S+?)_L(\d+)_", p)
        name, n_pairs = m.group(1).replace("_sv", ""), int(m.group(2))
        mc = re.search(r"_c(\d[\d.]*?)_", name + "_")
        c = float(mc.group(1)) if mc else float("nan")                    # learned speed if not fixed
        x, _ = assoc_recall(256, torch.Generator().manual_seed(123), n_pairs=n_pairs)
        model = build_model(name, VOCAB, d=64, n_layers=2, max_len=x.shape[1])
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        model.eval()
        _, rec = capture(model, x)
        max_lag = 2 * n_pairs + 7                                         # first pair read by the last query
        print(f"{name}  (c = {c}, max lag {max_lag})")
        for li, r in enumerate(rec):
            eff, bw, wr = stats(r, n_pairs)
            print(f"  layer {li}: rotation/step (energy-weighted) {[round(v, 4) for v in eff.tolist()]}"
                  f"  90% bandwidth {[round(v, 4) for v in bw.tolist()]}  write energy {[round(v, 2) for v in wr.tolist()]}")
        eff, bw, wr = stats(rec[-1], n_pairs)
        h = int(wr.argmax())
        print(f"  retrieval head {h}: bandwidth x max lag = {bw[h].item() * max_lag:.2f} (coherence bound needs < pi);"
              f" ladder bandwidth c*(K-1)*2 = {c * 14:.3f} rad/step")


if __name__ == "__main__":
    main(sys.argv[1:])
