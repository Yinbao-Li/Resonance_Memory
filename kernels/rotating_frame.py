"""Proof of concept: the resonance memory in a rotating frame is a real gated linear attention.

Transition of feature f: lambda_{t,f} = exp(dt_t * (-alpha_f + i * Omega_f)), dt_t shared by the head.
With the clock Lam_t = sum_{u<=t} dt_u, the readout of source s at query t is

    Re( conj(q_t) k_s ) * exp(...)  =  exp(-alpha_f (Lam_t - Lam_s)) * Re( conj(q~_t) k~_s ),
    q~_t = q_t exp(-i Omega Lam_t),   k~_s = k_s exp(-i Omega Lam_s)   (data-dependent RoPE)

so the layer equals a REAL linear attention with key dim 2F ([Re, Im]) and per-dim decay exp(-alpha dt)
(GLA form), or a scalar decay per head if alpha is tied within the head (SSD / simple-GLA form).
With harmonic features and tied alpha, the intra-chunk score needs only the K base modes:
    S = <q~, k~>_K (complex),  score = rho_ts Re S + rho_ts^2 Re S^2       (kernel trick)

Checks (float64): naive recurrence == rotating-frame real GLA == kernel-trick harmonic form.
    python kernels/rotating_frame.py
"""
import torch

torch.manual_seed(0)
dtype = torch.float64
B, T, K, dv = 2, 40, 6, 5
iu, ju = torch.triu_indices(K, K)
wt = torch.where(iu == ju, torch.tensor(1.0, dtype=dtype), torch.tensor(2.0, dtype=dtype).sqrt())


def harm(z):
    return torch.cat([z, wt * z[..., iu] * z[..., ju]], -1)


def naive(q, k, v, dt, alpha, omega):
    """h_t = lambda_t * h_{t-1} + v_t (x) k_t ; y_t = Re(h_t . conj(q_t)) (features already applied)."""
    F_ = q.shape[-1]
    h = torch.zeros(B, dv, F_, dtype=torch.complex128)
    ys = []
    for t in range(T):
        lam = torch.exp(dt[:, t, None] * torch.complex(-alpha, omega))              # (B, F)
        h = lam[:, None, :] * h + v[:, t, :, None] * k[:, t, None, :]
        ys.append((h * q[:, t, None, :].conj()).sum(-1).real)
    return torch.stack(ys, 1)                                                      # (B, T, dv)


def rotating_frame(q, k, v, dt, alpha, omega):
    """Quadratic (attention) form of a real GLA after a data-dependent rotation of q and k."""
    Lam = torch.cumsum(dt, 1)                                                      # (B, T) clock
    rot = torch.exp(-1j * omega * Lam[..., None])                                  # (B, T, F)
    qt, kt = q * rot, k * rot
    qr = torch.cat([qt.real, qt.imag], -1)                                         # real key dim 2F
    kr = torch.cat([kt.real, kt.imag], -1)
    a2 = torch.cat([alpha, alpha])
    decay = torch.exp(-a2 * (Lam[:, :, None, None] - Lam[:, None, :, None]))      # (B, T, S, 2F)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, :, :, None]
    score = (qr[:, :, None] * kr[:, None, :] * torch.where(mask, decay, 0)).sum(-1)
    return torch.einsum("bts,bsd->btd", score, v)


def harmonic_kernel_trick(q0, k0, v, dt, a, c_omega):
    """Tied damping a per head, ladder Omega_m = c*m. Score from K base modes only."""
    Lam = torch.cumsum(dt, 1)
    m = torch.arange(K, dtype=dtype)
    rot = torch.exp(-1j * c_omega * m * Lam[..., None])
    S = torch.einsum("btf,bsf->bts", (q0 * rot).conj(), k0 * rot)                 # complex, K-dim
    rho = torch.exp(-a * (Lam[:, :, None] - Lam[:, None, :]))
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))[None]
    score = torch.where(mask, rho * S.real + rho ** 2 * (S ** 2).real, 0)
    return torch.einsum("bts,bsd->btd", score, v)


q0 = torch.randn(B, T, K, dtype=torch.complex128)
k0 = torch.randn(B, T, K, dtype=torch.complex128)
v = torch.randn(B, T, dv, dtype=dtype)
dt = torch.nn.functional.softplus(torch.randn(B, T, dtype=dtype))
c = 0.07
omega_base = c * torch.arange(K, dtype=dtype) + 0.01 * torch.randn(K, dtype=dtype)   # ladder + corrections
alpha_base = torch.rand(K, dtype=dtype) * 0.05

# 1) general case: per-mode damping and frequencies, harmonic features
q, k = harm(q0), harm(k0)
omega = torch.cat([omega_base, omega_base[iu] + omega_base[ju]])
alpha = torch.cat([alpha_base, alpha_base[iu] + alpha_base[ju]])
y_ref = naive(q, k, v, dt, alpha, omega)
y_rf = rotating_frame(q, k, v, dt, alpha, omega)
print(f"naive vs rotating-frame real GLA (per-dim decay): max err {(y_ref - y_rf).abs().max():.2e}")

# 2) tied damping, exact ladder: kernel trick with K base modes
a = 0.03
om = c * torch.arange(K, dtype=dtype)
omega2 = torch.cat([om, om[iu] + om[ju]])
alpha2 = torch.cat([torch.full((K,), a, dtype=dtype), torch.full((len(iu),), 2 * a, dtype=dtype)])
y_ref2 = naive(q, k, v, dt, alpha2, omega2)
y_kt = harmonic_kernel_trick(q0, k0, v, dt, a, c)
print(f"naive vs harmonic kernel trick (tied damping):     max err {(y_ref2 - y_kt).abs().max():.2e}")
F_ = K + K * (K + 1) // 2
print(f"intra-chunk score cost per (t,s): explicit 2F = {2 * F_} real MACs vs kernel trick ~{4 * K + 6} "
      f"(K={K}); for K=12: {2 * (12 + 78)} vs {4 * 12 + 6}")
