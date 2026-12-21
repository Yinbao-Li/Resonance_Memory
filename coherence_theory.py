"""Phase-coherence prediction for content recall in a rotating wave memory.

A stored item written Delta steps before the query comes back as

    r(Delta) = sum_f w_f * exp(i * Omega_f * Delta) * <k_f, q_f>,

where Omega_f is the rotation of feature f per step and w_f its share of the key energy. When the
query matches the key's content, the match is coherent only if the phases Omega_f * Delta stay
aligned across features. The surviving fraction of the signal is the coherence

    A(Delta) = | sum_f w_f exp(i Omega_f Delta) | / sum_f w_f.

* plain modes:    Omega_k = c * k, k = 0..K-1, equal weights      -> Dirichlet kernel, first null at
                  c * K * Delta = 2 pi. Content recall needs c * (K - 1) * Delta well below pi.
* harmonic modes: the first-order modes (half the key energy) plus pairs z_i z_j rotating at the
                  sum frequency c * (i + j) (the other half). The spread of frequencies doubles,
                  so the critical speed halves.

Averaging A over the task's key-query lags gives the predicted coherence C(c). The prediction to
test: accuracy collapses where C(c) falls, and the harmonic model collapses at about half the
speed of the plain one.

    python coherence_theory.py                         # prints C(c) and the critical speeds
"""
import numpy as np


def assoc_lags(n_pairs=16, n_queries=8):
    """Key-value pair i (value at 2i+1, where the conv binds it) read by query j at 2n + j."""
    return np.array([2 * n_pairs + j - (2 * i + 1) for i in range(n_pairs) for j in range(n_queries)])


def features(K, harmonic):
    """(frequency index, weight) of every key feature, weights summing to 1."""
    idx = [(k, 1.0 / K) for k in range(K)]
    if not harmonic:
        return np.array([i for i, _ in idx]), np.array([w for _, w in idx])
    pairs = [(i + j, (1.0 if i == j else 2.0) / K ** 2) for i in range(K) for j in range(i, K)]
    allf = [(i, 0.5 * w) for i, w in idx] + [(i, 0.5 * w) for i, w in pairs]
    return np.array([i for i, _ in allf]), np.array([w for _, w in allf])


def coherence(c, K=8, harmonic=False, lags=None):
    lags = assoc_lags() if lags is None else lags
    f, w = features(K, harmonic)
    phase = np.exp(1j * c * np.outer(lags, f))                    # (lags, features)
    return float(np.mean(np.abs(phase @ w)))


def critical_speed(K=8, harmonic=False, level=0.5, lags=None):
    cs = np.logspace(-4, 0, 4000)
    vals = np.array([coherence(c, K, harmonic, lags) for c in cs])
    return float(cs[np.argmax(vals < level)])


if __name__ == "__main__":
    lags = assoc_lags()
    print(f"assoc 16 pairs: key-query lags {lags.min()}..{lags.max()}, mean {lags.mean():.1f}")
    for h in (False, True):
        name = "harmonic" if h else "plain"
        print(f"  {name:8s} K=8  critical speed (coherence 0.5): c* = {critical_speed(8, h):.4f}")
    print("\n  c        plain   harmonic")
    for c in (0.002, 0.005, 0.01, 0.02, 0.05, 0.2):
        print(f"  {c:<7}  {coherence(c, 8, False):.3f}   {coherence(c, 8, True):.3f}")
