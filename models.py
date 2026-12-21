"""Wave-propagation sequence models (FNO-style spectral propagator) and baselines.

WaveLayer keeps a hidden field u(x) on a latent spatial grid of M points with C channels.
The field is stored in Fourier space as K complex modes per channel. Each step:

    h_t = lambda_t * h_{t-1} + gamma_t * source(token_t)      (per mode, complex)
    u_t = irfft(h_t)                                          (back to space)
    y_t = readout(GELU(W u_t))                                (interference -> features)

lambda = exp(dt * (-damping + i * omega)) with a wave dispersion relation
omega_k = speed_c * k + correction_ck. When `selective=True`, dt and a frequency
shift depend on the current token, so how an item resonates with what is already in
the medium depends on its content.

* linear mode: the propagation is linear in h, so it is a diagonal complex SSM and is
  trained in parallel with an associative scan.
* nonlinear mode: after each step the field gets a nonlinear update in space
  (u += alpha * tanh(W_nl u)) and is projected back to K modes. This must run step by step.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import warnings

warnings.filterwarnings("ignore", message=".*torch.cpu.amp.autocast.*")


def complex_scan(a, b):
    """Inclusive scan of h_t = a_t * h_{t-1} + b_t along dim 1 (h_{-1} = 0).

    Hillis-Steele doubling: O(T log T) work, O(log T) sequential depth.
    """
    T = a.shape[1]
    step = 1
    while step < T:
        a_prev = torch.cat([torch.ones_like(a[:, :step]), a[:, :-step]], dim=1)
        b_prev = torch.cat([torch.zeros_like(b[:, :step]), b[:, :-step]], dim=1)
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b


def _resonance_chunk(q, k, v, loglam, h, mask, complex_out=False):
    """One chunk: q, k, loglam (B, C, H, F) complex, v (B, C, H, dv), carried state h (B, H, dv, F)."""
    L = torch.cumsum(loglam, dim=1)                                         # (B, C, H, F)
    diff = L[:, :, None] - L[:, None, :]                                    # (B, Ct, Cs, H, F)
    D = torch.exp(torch.where(mask, diff, torch.zeros_like(diff))) * mask   # decay s -> t, 0 if masked
    score = torch.einsum("bthf,bshf,btshf->btsh", q.conj(), k, D)
    if complex_out:                                                         # keep both quadratures
        y = torch.einsum("btsh,bshd->bthd", score, v.to(score.dtype))
        y = y + torch.einsum("bthf,bhdf->bthd", q.conj() * torch.exp(L), h)
    else:
        y = torch.einsum("btsh,bshd->bthd", score.real, v)
        y = y + torch.einsum("bthf,bhdf->bthd", q.conj() * torch.exp(L), h).real   # from earlier chunks
    Ltot = L[:, -1]                                                         # (B, H, F)
    h = torch.exp(Ltot)[:, :, None, :] * h + torch.einsum(
        "bshf,bshd->bhdf", k * torch.exp(Ltot[:, None] - L), v.to(k.dtype))
    return y, h


def chunked_resonance(q, k, v, loglam, chunk=16, exclude_self=False, checkpoint=True, complex_out=False):
    """Memory-light exact form of  h_t = lam_t h_{t-1} + v_t (outer) k_t,  y_t = Re(h_t . conj(q_t)).

    q, k, loglam: (B, T, H, F) complex (loglam = log lam, Re <= 0); v: (B, T, H, dv) real -> y (B, T, H, dv).
    Inside a chunk the output is computed in attention form with the decay matrix exp(L_t - L_s); across
    chunks a (B, H, dv, F) state is carried. Every exponent has a non-positive real part, so it is
    numerically stable. With checkpoint=True each chunk is recomputed in the backward pass, so peak memory
    is one chunk's decay matrix plus the chunk-boundary states (the full Hillis-Steele scan stores the
    (B, T, H, dv, F) state at every doubling level). exclude_self drops the s = t term (read-before-write).
    """
    B, T, H, Fd = k.shape
    dv = v.shape[-1]
    C = min(chunk, T)
    t_idx = torch.arange(C, device=k.device)
    mask = (t_idx[:, None] > t_idx[None, :]) if exclude_self else (t_idx[:, None] >= t_idx[None, :])
    mask = mask[None, :, :, None, None]                                     # (1, Ct, Cs, 1, 1)
    h = torch.zeros(B, H, dv, Fd, dtype=k.dtype, device=k.device)
    ys = []
    for s0 in range(0, T, C):
        sl = slice(s0, s0 + C)
        args = (q[:, sl], k[:, sl], v[:, sl], loglam[:, sl], h, mask[:, :q[:, sl].shape[1], :q[:, sl].shape[1]],
                complex_out)
        if checkpoint and torch.is_grad_enabled():
            y, h = torch.utils.checkpoint.checkpoint(_resonance_chunk, *args, use_reentrant=False)
        else:
            y, h = _resonance_chunk(*args)
        ys.append(y)
    return torch.cat(ys, dim=1)


def _rotframe_chunk(qb, kb, g, v, lam_clock, a, omega, iu, ju, pw, h1, h2, mask):
    """One chunk of the rotating-frame form (tied damping a per head, frequencies omega per mode).

    qb, kb: (B, C, H, K) complex base waves; g: (B, C, H) write gate; v: (B, C, H, dv);
    lam_clock: (B, C, H) step sizes dt; a: (H,) damping; omega: (H, K); h1: (B, H, dv, K) and
    h2: (B, H, dv, P) complex states (first- and second-order features, P = K(K+1)/2) or None.
    """
    Lam = torch.cumsum(lam_clock, dim=1)                                    # proper time since chunk start
    rot = torch.exp(torch.complex(torch.zeros_like(Lam[..., None]), -Lam[..., None] * omega))  # (B,C,H,K)
    Q, Kr = qb * rot, kb * rot                                              # rotating frame
    dL = Lam[:, :, None] - Lam[:, None, :]                                  # (B, Ct, Cs, H)
    rho = torch.exp(-a * torch.where(mask, dL, torch.zeros_like(dL))) * mask
    S = torch.einsum("bthk,bshk->btsh", Q.conj(), Kr)                       # base-mode overlap, complex
    score = rho * S.real
    if h2 is not None:
        score = score + rho ** 2 * (S * S).real                             # kernel trick: Re <phi2 q, phi2 k>
    score = score * g[:, None]                                              # gate of the source token
    y = torch.einsum("btsh,bshd->bthd", score, v)
    # contribution of earlier chunks (explicit features, decay a per order)
    e1 = torch.exp(-a * Lam)[..., None]                                     # (B, C, H, 1)
    y = y + torch.einsum("bthk,bhdk->bthd", (Q * e1).conj(), h1).real
    if h2 is not None:
        Q2 = Q[..., iu] * Q[..., ju] * pw
        y = y + torch.einsum("bthp,bhdp->bthd", (Q2 * e1 ** 2).conj(), h2).real
    # carry the state to the end of the chunk
    LamC = Lam[:, -1]                                                       # (B, H)
    dec = torch.exp(-a * (LamC[:, None] - Lam))[..., None]                  # (B, C, H, 1)
    rotC = torch.exp(torch.complex(torch.zeros_like(LamC[..., None]), LamC[..., None] * omega))   # (B,H,K)
    vg = (v * g[..., None]).to(Q.dtype)
    h1 = torch.exp(-a * LamC)[..., None, None] * rotC[:, :, None] * h1 \
        + rotC[:, :, None] * torch.einsum("bshk,bshd->bhdk", Kr * dec, vg)
    if h2 is not None:
        K2 = Kr[..., iu] * Kr[..., ju] * pw
        rot2 = rotC[..., iu] * rotC[..., ju]
        h2 = torch.exp(-2 * a * LamC)[..., None, None] * rot2[:, :, None] * h2 \
            + rot2[:, :, None] * torch.einsum("bshp,bshd->bhdp", K2 * dec ** 2, vg)
    return y, h1, h2


def _cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def _rotframe_chunk_real(qr, qi, kr, ki, g, v, dtc, ad, omega, iu, ju, pw, h1r, h1i, h2r, h2i, mask):
    """Real-arithmetic version of _rotframe_chunk (same math; real tensors so matmuls use tensor cores and the
    function compiles). States: h1 (B,H,dv,K) and h2 (B,H,dv,P) as (real, imag) pairs; h2r is None if plain."""
    Lam = torch.cumsum(dtc, dim=1)                                          # (B, C, H) rotation clock
    Dk = torch.cumsum(ad, dim=1)                                            # (B, C, H) accumulated damping
    ph = -Lam[..., None] * omega                                            # rotation angle (B, C, H, K)
    cr, ci = torch.cos(ph), torch.sin(ph)
    Qr, Qi = _cmul(qr, qi, cr, ci)
    Kr, Ki = _cmul(kr, ki, cr, ci)
    dD = Dk[:, :, None] - Dk[:, None, :]                                    # (B, Ct, Cs, H)
    rho = torch.exp(-torch.where(mask, dD, torch.zeros_like(dD))) * mask
    Sr = torch.einsum("bthk,bshk->btsh", Qr, Kr) + torch.einsum("bthk,bshk->btsh", Qi, Ki)
    score = rho * Sr
    if h2r is not None:
        Si = torch.einsum("bthk,bshk->btsh", Qr, Ki) - torch.einsum("bthk,bshk->btsh", Qi, Kr)
        score = score + rho * rho * (Sr * Sr - Si * Si)
    score = score * g[:, None]
    y = torch.einsum("btsh,bshd->bthd", score, v)
    e1 = torch.exp(-Dk)[..., None]
    y = y + torch.einsum("bthk,bhdk->bthd", Qr * e1, h1r) + torch.einsum("bthk,bhdk->bthd", Qi * e1, h1i)
    if h2r is not None:
        Q2r, Q2i = _cmul(Qr[..., iu], Qi[..., iu], Qr[..., ju], Qi[..., ju])
        e2 = e1 * e1 * pw
        y = y + torch.einsum("bthp,bhdp->bthd", Q2r * e2, h2r) + torch.einsum("bthp,bhdp->bthd", Q2i * e2, h2i)
    LamC = Lam[:, -1]                                                       # (B, H)
    DC = Dk[:, -1]
    dec = torch.exp(-(DC[:, None] - Dk))[..., None]                         # (B, C, H, 1)
    rr, ri = torch.cos(LamC[..., None] * omega), torch.sin(LamC[..., None] * omega)   # (B, H, K)
    vg = v * g[..., None]
    sr = torch.einsum("bshk,bshd->bhdk", Kr * dec, vg)
    si = torch.einsum("bshk,bshd->bhdk", Ki * dec, vg)
    d1 = torch.exp(-DC)[..., None, None]
    h1r, h1i = _cmul(rr[:, :, None], ri[:, :, None], d1 * h1r + sr, d1 * h1i + si)
    if h2r is not None:
        K2r, K2i = _cmul(Kr[..., iu], Ki[..., iu], Kr[..., ju], Ki[..., ju])
        dec2 = dec * dec * pw
        s2r = torch.einsum("bshp,bshd->bhdp", K2r * dec2, vg)
        s2i = torch.einsum("bshp,bshd->bhdp", K2i * dec2, vg)
        r2r, r2i = _cmul(rr[..., iu], ri[..., iu], rr[..., ju], ri[..., ju])
        d2 = d1 * d1
        h2r, h2i = _cmul(r2r[:, :, None], r2i[:, :, None], d2 * h2r + s2r, d2 * h2i + s2i)
    return y, h1r, h1i, h2r, h2i


_rotframe_chunk_compiled = None


def rotframe_resonance_real(qb, kb, g, v, dt, a, omega, harm=None, chunk=128, checkpoint=False, compile=True):
    """rotframe_resonance with real arithmetic (and torch.compile of the chunk function when compile=True)."""
    global _rotframe_chunk_compiled
    fn = _rotframe_chunk_real
    if compile and qb.is_cuda:
        if _rotframe_chunk_compiled is None:
            _rotframe_chunk_compiled = torch.compile(_rotframe_chunk_real, dynamic=False)
        fn = _rotframe_chunk_compiled
    B, T, H, K = kb.shape
    dv = v.shape[-1]
    C = min(chunk, T)
    t_idx = torch.arange(C, device=kb.device)
    mask = (t_idx[:, None] >= t_idx[None, :])[None, :, :, None]
    z = lambda n: torch.zeros(B, H, dv, n, dtype=v.dtype, device=v.device)
    h1r, h1i = z(K), z(K)
    iu = ju = pw = h2r = h2i = None
    if harm is not None:
        iu, ju, pw = harm
        h2r, h2i = z(len(iu)), z(len(iu))
    qr, qi, kr, ki = qb.real.contiguous(), qb.imag.contiguous(), kb.real.contiguous(), kb.imag.contiguous()
    ad = a * dt                                                             # damping per step, (B, T, H)
    ys = []
    for s0 in range(0, T, C):
        sl = slice(s0, s0 + C)
        n = qb[:, sl].shape[1]
        f = fn if n == C else _rotframe_chunk_real                          # ragged tail: eager
        args = (qr[:, sl], qi[:, sl], kr[:, sl], ki[:, sl], g[:, sl], v[:, sl], dt[:, sl], ad[:, sl], omega, iu, ju,
                pw, h1r, h1i, h2r, h2i, mask[:, :n, :n])
        if checkpoint and torch.is_grad_enabled():
            y, h1r, h1i, h2r, h2i = torch.utils.checkpoint.checkpoint(f, *args, use_reentrant=False)
        else:
            y, h1r, h1i, h2r, h2i = f(*args)
        ys.append(y)
    return torch.cat(ys, dim=1)


def rotframe_resonance(qb, kb, g, v, dt, a, omega, harm=None, chunk=64, checkpoint=True):
    """Resonance memory in the rotating frame (tied damping per head). Equals chunked_resonance on the
    harmonic features phi(q), phi(k) * g with loglam = dt * (-a + i omega) per base mode (and the sum for
    second-order features), but never forms per-feature decay matrices: the intra-chunk score uses the K base
    modes only (Re S + Re S^2, S = <q~, k~>), and only the carried state has the F explicit features.
    harm: None (plain modes) or (iu, ju, pw) of the harmonic map.
    """
    B, T, H, K = kb.shape
    dv = v.shape[-1]
    C = min(chunk, T)
    t_idx = torch.arange(C, device=kb.device)
    mask = (t_idx[:, None] >= t_idx[None, :])[None, :, :, None]
    h1 = torch.zeros(B, H, dv, K, dtype=kb.dtype, device=kb.device)
    iu = ju = pw = None
    h2 = None
    if harm is not None:
        iu, ju, pw = harm
        h2 = torch.zeros(B, H, dv, len(iu), dtype=kb.dtype, device=kb.device)
    ys = []
    for s0 in range(0, T, C):
        sl = slice(s0, s0 + C)
        n = qb[:, sl].shape[1]
        args = (qb[:, sl], kb[:, sl], g[:, sl], v[:, sl], dt[:, sl], a, omega, iu, ju, pw, h1, h2,
                mask[:, :n, :n])
        if checkpoint and torch.is_grad_enabled():
            y, h1, h2 = torch.utils.checkpoint.checkpoint(_rotframe_chunk, *args, use_reentrant=False)
        else:
            y, h1, h2 = _rotframe_chunk(*args)
        ys.append(y)
    return torch.cat(ys, dim=1)


def _decay_chunk_real(q, k, v, logd, h, mask):
    """Real linear attention chunk with decay. q, k: (B,C,H,N); v: (B,C,H,dv); logd: (B,C,H,1) scalar or
    (B,C,H,N) per-dim log decay (<= 0); h: (B,H,dv,N)."""
    L = torch.cumsum(logd, dim=1)
    if logd.shape[-1] == 1:                                                 # scalar decay per head
        dL = (L[:, :, None] - L[:, None, :])[..., 0]                        # (B, Ct, Cs, H)
        D = torch.exp(torch.where(mask, dL, torch.zeros_like(dL))) * mask
        score = torch.einsum("bthn,bshn->btsh", q, k) * D
    else:
        dL = L[:, :, None] - L[:, None, :]                                  # (B, Ct, Cs, H, N)
        D = torch.exp(torch.where(mask[..., None], dL, torch.zeros_like(dL))) * mask[..., None]
        score = torch.einsum("bthn,bshn,btshn->btsh", q, k, D)
    y = torch.einsum("btsh,bshd->bthd", score, v)
    y = y + torch.einsum("bthn,bhdn->bthd", q * torch.exp(L), h)
    LC = L[:, -1]                                                           # (B, H, 1|N)
    h = torch.exp(LC)[:, :, None, :] * h + torch.einsum("bshn,bshd->bhdn", k * torch.exp(LC[:, None] - L), v)
    return y, h


_decay_chunk_compiled = None


def decay_attention_real(q, k, v, logd, chunk=128, compile=True):
    """y_t = sum_{s<=t} (q_t . k_s * exp(L_t - L_s)) v_s for real q, k with scalar (logd (...,1)) or per-dim decay.
    Exact; real arithmetic, no recomputation, compiled chunk (same math as chunked_resonance with real inputs)."""
    global _decay_chunk_compiled
    fn = _decay_chunk_real
    if compile and q.is_cuda:
        if _decay_chunk_compiled is None:
            _decay_chunk_compiled = torch.compile(_decay_chunk_real, dynamic=False)
        fn = _decay_chunk_compiled
    B, T, H, N = k.shape
    if logd.shape[-1] != 1:
        chunk = min(chunk, 64)                                              # per-dim decay: (C, C, N) tensors
    C = min(chunk, T)
    t_idx = torch.arange(C, device=k.device)
    mask = (t_idx[:, None] >= t_idx[None, :])[None, :, :, None]
    h = torch.zeros(B, H, v.shape[-1], N, dtype=v.dtype, device=v.device)
    ys = []
    for s0 in range(0, T, C):
        sl = slice(s0, s0 + C)
        n = q[:, sl].shape[1]
        f = fn if n == C else _decay_chunk_real
        y, h = f(q[:, sl], k[:, sl], v[:, sl], logd[:, sl], h, mask[:, :n, :n])
        ys.append(y)
    return torch.cat(ys, dim=1)


def gated_delta_chunk(q, k, v, beta, loga, chunk=64):
    """Exact chunked gated delta rule (same recurrence as the per-step loop in LinearAttnLayer 'gdn'):
        h_t = a_t h_{t-1};  h_t += beta_t (v_t - h_t k_t) k_t^T;  y_t = h_t q_t
    q, k (B,T,H,N), v (B,T,H,Dv), beta, loga (B,T,H). Within a chunk the delta-rule writes are resolved with the
    WY / UT form (I + tril(diag(beta) K K^T * Gamma, -1))^{-1} (Yang et al. 2024/2025), across chunks a state carry.
    Float32 throughout."""
    dt = v.dtype
    q, k, v, beta, loga = (t.float() for t in (q, k, v, beta, loga))
    B, T, H, N = k.shape
    C = min(chunk, T)
    pad = (-T) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
        beta, loga = (F.pad(t, (0, 0, 0, pad)) for t in (beta, loga))
    M = q.shape[1] // C
    # (B, H, M, C, .)
    rs = lambda t: t.reshape(B, M, C, H, -1).permute(0, 3, 1, 2, 4)
    q, k, v = rs(q), rs(k), rs(v)
    beta, g = rs(beta[..., None])[..., 0], rs(loga[..., None])[..., 0].cumsum(-1)   # (B, H, M, C)
    tri = torch.ones(C, C, dtype=torch.bool, device=k.device).tril()
    gam = torch.exp((g[..., :, None] - g[..., None, :]).masked_fill(~tri, -float("inf")))  # (B,H,M,C,C), incl. diag
    kb = k * beta[..., None]
    A = (kb @ k.transpose(-1, -2)) * gam
    A = A.tril(-1)                                                                # strictly lower
    eye = torch.eye(C, device=k.device)
    rhs = torch.cat([v * beta[..., None], kb * torch.exp(g)[..., None]], dim=-1)
    sol = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    u, w = sol[..., :v.shape[-1]], sol[..., v.shape[-1]:]
    qk = (q @ k.transpose(-1, -2)) * gam                                          # causal, incl. diag
    qg = q * torch.exp(g)[..., None]
    kd = k * torch.exp(g[..., -1:] - g)[..., None]
    S = torch.zeros(B, H, N, v.shape[-1], device=k.device)
    ys = []
    for i in range(M):
        vn = u[:, :, i] - w[:, :, i] @ S
        ys.append(qg[:, :, i] @ S + qk[:, :, i] @ vn)
        S = torch.exp(g[:, :, i, -1])[..., None, None] * S + kd[:, :, i].transpose(-1, -2) @ vn
    y = torch.stack(ys, dim=2).permute(0, 2, 3, 1, 4).reshape(B, M * C, H, -1)
    return y[:, :T].to(dt)


_gdn_compiled = None


def complex_scan_mat(a, b):
    """Inclusive scan of h_t = A_t h_{t-1} + b_t with 2x2 matrices A_t (..., 2, 2) and vectors b_t (..., 2)."""
    T = a.shape[1]
    step = 1
    while step < T:
        eye = torch.eye(2, dtype=a.dtype, device=a.device).expand_as(a[:, :step])
        a_prev = torch.cat([eye, a[:, :-step]], dim=1)
        b_prev = torch.cat([torch.zeros_like(b[:, :step]), b[:, :-step]], dim=1)
        b = (a @ b_prev.unsqueeze(-1)).squeeze(-1) + b
        a = a @ a_prev
        step *= 2
    return b


class MLPBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.net(self.norm(x))


class WaveLayer(nn.Module):
    def __init__(self, d, channels=16, grid=16, modes=8, readout_pts=4,
                 selective=True, nonlinear=False):
        super().__init__()
        assert modes <= grid // 2 + 1, "modes must be <= grid // 2 + 1"
        self.C, self.M, self.K, self.P = channels, grid, modes, readout_pts
        self.selective, self.nonlinear = selective, nonlinear

        self.norm = nn.LayerNorm(d)
        self.inject = nn.Linear(d, 2 * channels * modes)          # token -> complex source per mode

        # Dispersion relation omega_ck = speed_c * k + corr_ck (rad / step), damping per mode.
        self.register_buffer("k", torch.arange(modes, dtype=torch.float32))
        self.log_speed = nn.Parameter(torch.log(torch.rand(channels) * 0.29 + 0.01))
        self.omega_corr = nn.Parameter(torch.zeros(channels, modes))
        self.log_damp = nn.Parameter(torch.log(torch.rand(channels, modes) * 0.09 + 0.01))

        if selective:
            self.dt_proj = nn.Linear(d, channels)
            self.domega_proj = nn.Linear(d, channels)
            for lin in (self.dt_proj, self.domega_proj):
                nn.init.normal_(lin.weight, std=0.02)
            nn.init.constant_(self.dt_proj.bias, math.log(math.e - 1))  # softplus -> 1
            nn.init.zeros_(self.domega_proj.bias)

        if nonlinear:
            self.nl = nn.Conv1d(channels, channels, 1)
            self.alpha = nn.Parameter(torch.tensor(0.1))

        # Readout: local mixing in space (FNO "W" path) + nonlinearity, then learned
        # spatial probes that sample the interference pattern.
        self.mix = nn.Conv1d(channels, channels, 1)
        self.spatial = nn.Parameter(torch.randn(grid, readout_pts) / math.sqrt(grid))
        self.out = nn.Linear(channels * readout_pts, d)
        self.mlp = MLPBlock(d)

    def coefficients(self, xn):
        B, T, _ = xn.shape
        src = self.inject(xn).view(B, T, self.C, self.K, 2)
        src = torch.complex(src[..., 0], src[..., 1])

        omega = torch.exp(self.log_speed)[:, None] * self.k + self.omega_corr   # (C, K)
        damp = torch.exp(self.log_damp)                                         # (C, K)
        if self.selective:
            dt = F.softplus(self.dt_proj(xn))[..., None]                        # (B, T, C, 1)
            dom = self.domega_proj(xn)[..., None]
            phase = dt * (omega + dom)
            logmag = -dt * damp
        else:
            phase = omega.expand(B, T, -1, -1)
            logmag = (-damp).expand(B, T, -1, -1)

        lam = torch.polar(torch.exp(logmag), phase)
        gamma = torch.sqrt((-torch.expm1(2 * logmag)).clamp_min(1e-6))         # keeps |h| ~ O(1)
        return lam, gamma * src

    def propagate(self, lam, src):
        if not self.nonlinear:
            h = complex_scan(lam, src)                                          # (B, T, C, K)
            return torch.fft.irfft(h, n=self.M, dim=-1, norm="ortho")          # (B, T, C, M)

        B, T = src.shape[:2]
        h = torch.zeros(B, self.C, self.K, dtype=src.dtype, device=src.device)
        fields = []
        for t in range(T):
            h = lam[:, t] * h + src[:, t]
            u = torch.fft.irfft(h, n=self.M, dim=-1, norm="ortho")             # (B, C, M)
            u = u + self.alpha * torch.tanh(self.nl(u))                        # nonlinear medium
            h = torch.fft.rfft(u, dim=-1, norm="ortho")[..., : self.K]          # back to K modes
            fields.append(u)
        return torch.stack(fields, dim=1)

    def readout(self, u):
        B, T, C, M = u.shape
        z = F.gelu(self.mix(u.reshape(B * T, C, M)))
        z = torch.einsum("ncm,mp->ncp", z, self.spatial).reshape(B, T, C * self.P)
        return self.out(z)

    def forward(self, x):
        lam, src = self.coefficients(self.norm(x))
        x = x + self.readout(self.propagate(lam, src))
        return self.mlp(x)


class ResonanceLayer(nn.Module):
    """Items as waves, retrieval by resonance.

    Each token emits a key wave k_t (K complex modes) that carries a value v_t (dv per head).
    The medium stores the superposition

        h_t = lambda_t * h_{t-1} + v_t (outer) k_t        (each mode rotates/decays at its own frequency)

    and the current token reads it with a query wave q_t:

        y_t = Re( sum_k h_t[:, k] * conj(q_t[k]) )

    Modes in phase with the query add up and modes out of phase cancel, so a query retrieves the values
    whose key waves resonate with it. lambda uses the same dispersion relation as WaveLayer;
    with selective=True the step size dt depends on the token (content-dependent memory).
    A short causal convolution lets a token see its neighbours (binds key to value).
    """

    def __init__(self, d, heads=4, modes=16, conv=4, selective=True, max_speed=0.3, phase_keys=False,
                 huygens=0, delta=False, harmonic=False, whiten=False, polar=False, tied=False,
                 fixed_speed=None, wgate=False, qknorm=False, rbw=False, dwrite=False, vdim=None,
                 nogn=False, nogate=False, nomlp=False, dtie=False, rf=False, cofreq=False, pilot=False,
                 trap=False, dda=False, dskip=False, dskip_mem=False, dskip_tok=False, dskip_win=False, qkbias=False,
                 wgate_mlp=False, pz=0, nf=0, nf_tok=False, pz_sep=0, cq=False, nb=0,
                 wdemod=False, mpilot=False):
        super().__init__()
        assert vdim is not None or d % heads == 0
        # dtie: one damping per head (second-order features decay at 2x). rf: rotating-frame fast path
        # (rotframe_resonance), exact for dtie models without noise injection / polar / delta / whiten / huygens.
        assert not rf or dtie, "rf needs tied damping (dtie)"
        # rf defaults from the A100 benchmark (2026-12-13): chunk 128, no recomputation, compiled -> 77k tok/s
        self.dtie, self.rf, self.rf_chunk, self.rf_compile = dtie, rf, 128, True
        # cofreq: every mode of a head rotates at the same frequency c (no ladder). pilot: carrier recovery --
        # a constant pilot channel is written with every value; the complex readout is demodulated by the
        # pilot's phase (first order by conj(p), second order by conj(p)^2), and the pilot phase itself is
        # passed on as a position feature. Makes content recall independent of rotation speed.
        self.cofreq, self.pilot = cofreq, pilot
        # Cross-modal options (train_xmodal.py; plans/xmodal_mqar_2026-12-20.md). Both read self.mod_ids, a (B, T)
        # LongTensor set from outside before forward: 0 other, 1 modality A, 2 modality B, 3 pilot A, 4 pilot B.
        # wdemod: static per-modality demodulator, every base mode of q and k is multiplied by g e^{i theta}
        # (one gain and phase per modality, head and mode; identity at init). mpilot: in-context modal carrier
        # recovery. The pilot pair (the same reference item seen in A and in B) gives c = sum_j q_B,j conj(q_A,j)
        # per head and mode; every B-modality query is rotated by conj(c / |c|) into the A frame.
        self.wdemod, self.mpilot, self.mod_ids = wdemod, mpilot, None
        if wdemod:
            self.demod_theta = nn.Parameter(torch.zeros(5, heads, modes))
            self.demod_loggain = nn.Parameter(torch.zeros(5, heads, modes))
        self.qkbias = qkbias
        self.wgate_mlp = wgate_mlp
        if qkbias:
            init = torch.zeros(2, heads, modes)
            init[0] = 1.0 / math.sqrt(modes)                          # unit-norm real bias, as large as the waves
            self.q_bias, self.k_bias = nn.Parameter(init.clone()), nn.Parameter(init.clone())
        # Mamba-3 ingredients on the rf path (2026-12-13): trap = exponential-trapezoidal write (the previous pair,
        # evolved one step, is written again with weight 1 - lam_t), dda = data-dependent damping per head and token
        # (a_t = a_h * 2 sigmoid(u_t), = a_h at init), dskip = per-head skip y += D v_t.
        # dskip_mem: skip only on the short-memory half of heads (higher initial damping); long-memory
        # heads keep D = 0 so their readout stays the resonant memory. dskip_tok: signed token gate,
        # y += (D_h + u_{t,h}) v_t, with u = 0 at init so training starts as the plain skip.
        dskip = dskip or dskip_mem or dskip_tok or dskip_win
        self.dskip_win = dskip_win
        assert not (trap or dda or dskip) or rf, "trap/dda/dskip are implemented on the rf path"
        self.trap, self.dda, self.dskip = trap, dda, dskip
        self.dskip_mem, self.dskip_tok = dskip_mem, dskip_tok
        if trap:
            self.trap_proj = nn.Linear(d, heads)
            nn.init.zeros_(self.trap_proj.weight)
            nn.init.zeros_(self.trap_proj.bias)
        if dda:
            self.dda_proj = nn.Linear(d, heads)
            nn.init.zeros_(self.dda_proj.weight)
            nn.init.zeros_(self.dda_proj.bias)
        if dskip:
            self.Dskip = nn.Parameter(torch.ones(heads))
            if dskip_mem:
                mask = torch.zeros(heads)
                mask[heads // 2:] = 1
                self.register_buffer("skip_mask", mask)
            if dskip_tok:
                self.dskip_tok_proj = nn.Linear(d, heads)
                nn.init.zeros_(self.dskip_tok_proj.weight)
                nn.init.zeros_(self.dskip_tok_proj.bias)
            if dskip_win:
                # Lags 1..3 of the value stream. Zero at init, so training starts as the current-token skip.
                self.Dlag = nn.Parameter(torch.zeros(3, heads))
        # pz: pole-zero near field. The resonant memory is all-pole (every mode only decays and rotates); pz adds W
        # learned zeros, y_t += sum_{j<W} b_{h,j} Re(s + s^2)(q_t, k_{t-j}) v_{t-j}, with the same content score as
        # the memory readout (harmonic: <phi(q), phi(k)> = s + s^2) on unit-norm waves. b = 0 at init (exactly the
        # all-pole model); j = 0 generalizes the D skip, fixed b at W = 2 resembles Mamba-3's trapezoid write.
        self.pz = pz
        assert not pz or rf, "pz is implemented on the rf path"
        # pz_sep = r: the near field gets its own addressing (unit-norm q', k' of r dims per head, not the memory's
        # waves) and token-dependent zeros b_{h,j}(x_t) (linear in x_t, zero at init -> still the all-pole model).
        self.pz_sep = pz_sep
        if pz and pz_sep:
            self.nf_q = nn.Linear(d, heads * pz_sep)
            self.nf_k = nn.Linear(d, heads * pz_sep)
            self.nf_b = nn.Linear(d, pz * heads)
            nn.init.zeros_(self.nf_b.weight)
            nn.init.zeros_(self.nf_b.bias)
        elif pz:
            self.pz_b = nn.Parameter(torch.zeros(pz, heads))
        # nf: content-independent near field. Mixes the value stream at lags 1..W with learned per-head
        # coefficients, y += sum_{j=1..W} c_{h,j} v_{t-j}. Unlike pz, the mix does not use q·k, so a
        # non-recall token can still read its recent values. c = 0 at init (exactly the model without nf).
        # nf_tok adds a token residual u_{t,h,j} from the current window, also 0 at init.
        self.nf, self.nf_tok = nf, nf_tok
        assert not (nf or nf_tok) or rf, "nf is implemented on the rf path"
        assert not nf_tok or nf, "nf_tok needs a near-field window"
        if nf:
            self.nf_c = nn.Parameter(torch.zeros(nf, heads))
            if nf_tok:
                self.nf_tok_proj = nn.Linear(d, nf * heads)
                nn.init.zeros_(self.nf_tok_proj.weight)
                nn.init.zeros_(self.nf_tok_proj.bias)
        if pilot:
            self.pilot_pos = nn.Linear(4 * heads, d)                   # cos/sin of the two carriers per head
            nn.init.zeros_(self.pilot_pos.weight)
        assert not (polar and (delta or harmonic or whiten)), "polar is tested on its own"
        # vdim: value channels per head (default d // heads). Physical resonator count = heads * vdim * features.
        self.H, self.K, self.dv = heads, modes, (vdim or d // heads)
        Dv = self.H * self.dv
        self.selective, self.phase_keys, self.huygens = selective, phase_keys, huygens
        self.delta, self.harmonic, self.whiten, self.polar = delta, harmonic, whiten, polar
        self.P = 2 if polar else 1                                   # polarization components per mode
        self.wgate, self.qknorm, self.rbw = wgate, qknorm, rbw
        self.dwrite = dwrite   # delayed write: k, v come from tokens <= t-1 (gates/dt still see token t)
        # Eval-time hardware-noise injection (set from outside, 0 = off): multiplicative log-amplitude and
        # phase jitter on every base mode of lambda_t and k_t. Harmonic features inherit it physically.
        self.amp_noise, self.phase_noise = 0.0, 0.0
        # Further hardware effects for the digital twin (all 0 = ideal; set via train.set_hw):
        #   detune     static per-sequence frequency error of every resonator, std in rad per unit dt
        #   extra_damp extra loss (finite Q floor) added to every mode's damping, per unit dt
        #   det_noise  additive detector noise on the homodyne readout, relative to the readout rms
        #   dac_bits   quantization of the drive (key) amplitudes, bits per I/Q component (0 = off)
        self.detune, self.extra_damp, self.det_noise, self.dac_bits = 0.0, 0.0, 0.0, 0
        #   gain_err   static per-sequence calibration error: log-normal gain per mode on the drive and one
        #              common log-normal gain on the readout (std of the log gain)
        self.gain_err = 0.0
        self.chunk, self.legacy_scan = 16, False                     # legacy_scan: force the full scan
        if wgate:
            # Input-dependent write strength per head (Mamba's dt*B, GLA's input gate). Lets the model refuse
            # to write at tokens that carry no binding (e.g. queries), which otherwise inject fresh, weakly
            # decayed crosstalk right where the next query reads. wgmlp: two-layer gate for finer token control.
            if wgate_mlp:
                self.wg_proj = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, heads))
                nn.init.zeros_(self.wg_proj[-1].weight)
                nn.init.constant_(self.wg_proj[-1].bias, 1.0)
            else:
                self.wg_proj = nn.Linear(d, heads)
                nn.init.normal_(self.wg_proj.weight, std=0.02)
                nn.init.constant_(self.wg_proj.bias, 1.0)            # sigmoid(1) ~ 0.73 at init
        if qknorm:
            # Unit-norm base waves with a learned per-head gain. Bounds |phi(q)|, |phi(k)| (the harmonic map
            # squares magnitudes, so unnormalized keys can blow up the state and cause loss spikes).
            self.log_qk_gain = nn.Parameter(torch.zeros(heads))
        if delta:
            # Error-correcting write strength per head (delta rule).
            self.beta_proj = nn.Linear(d, heads)
        if whiten:
            self.log_eps = nn.Parameter(torch.full((heads,), math.log(0.5)))
        if polar:
            # Token-controlled waveplate per head: axis angle and retardance (near identity at init).
            self.wp_proj = nn.Linear(d, 2 * heads)
            nn.init.normal_(self.wp_proj.weight, std=0.02)
            nn.init.zeros_(self.wp_proj.bias)
        if harmonic:
            iu, ju = torch.triu_indices(modes, modes)
            self.register_buffer("iu", iu)
            self.register_buffer("ju", ju)
            # sqrt(2) on off-diagonal pairs so that <phi(q), phi(k)> contains (q . conj k)^2 exactly.
            self.register_buffer("pw", torch.where(iu == ju, 1.0, math.sqrt(2.0)))
        if huygens:
            # sigmoid(-4) ~ 0.02: starts as the plain readout and only uses the refinement once it helps
            # (early in training the first read is mostly noise, and re-emitting it amplifies the noise).
            self.huygens_mix = nn.Parameter(torch.full((heads,), -4.0))
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.q = nn.Linear(d, 2 * heads * modes * self.P)
        # tied: the same antenna pattern sends (key, from the conv output) and receives (query, from x)
        self.k = self.q if tied else nn.Linear(d, 2 * heads * modes * self.P)
        self.v = nn.Linear(d, Dv)
        self.gate = nn.Linear(d, Dv)
        self.out = nn.Linear(Dv, d)
        self.out_norm = nn.GroupNorm(heads, Dv)
        # Analog-native ablations: drop the readout GroupNorm, the SiLU output gate, the MLP block.
        self.nogn, self.nogate = nogn, nogate

        self.register_buffer("kk", torch.ones(modes) if cofreq else torch.arange(modes, dtype=torch.float32))
        # Wave speed (rad / step per mode index). Fast rotation makes retrieval depend on the distance
        # between key and query; slow rotation keeps it content-based.
        self.log_speed = nn.Parameter(torch.log(torch.rand(heads) * max_speed * 0.97 + max_speed * 0.03))
        self.omega_corr = nn.Parameter(torch.zeros(heads, modes))
        if fixed_speed is not None:
            # Rotation-speed sweep: exact dispersion omega_k = c * k in every head, not learned.
            self.log_speed = nn.Parameter(torch.full((heads,), math.log(fixed_speed)), requires_grad=False)
            self.omega_corr.requires_grad_(False)
        # Damping spread over several time scales (some heads remember long, some short).
        self.log_damp = nn.Parameter(torch.log(torch.logspace(-3, -0.5, heads)[:, None].repeat(1, 1 if dtie else modes)))
        # cq (constant Q across heads): damping a_h = c_h / Q with one learned Q per layer, base speeds c_h log-spaced
        # like the damping init -> fast heads forget fast, slow heads remember long (cochlea-like filter bank).
        # nb = n (wide-band near field): the last n heads are kept in a fast, short band, c in [0.3, 1.5] rad/step and
        # a >= 0.1 (memory <~ 10 tokens): position resolution ~ 1/bandwidth, for local addressing; the other heads
        # stay in the coherent (slow) band for content recall.
        self.cq, self.nb = cq, nb
        assert not (cq and nb), "cq and nb are tested separately"
        assert not ((cq or nb) and fixed_speed is not None)
        if cq:
            assert dtie, "cq needs tied damping"
            self.log_speed = nn.Parameter(torch.log(torch.logspace(-3, -0.5, heads)))
            self.log_damp_iq = nn.Parameter(torch.zeros(()))                  # log(1/Q), shared by the layer's heads
        if nb:
            assert dtie and 0 < nb < heads, "nb needs tied damping and some slow heads"
            mask = torch.zeros(heads, dtype=torch.bool)
            mask[heads - nb:] = True
            self.register_buffer("nb_mask", mask)
            with torch.no_grad():
                self.log_speed[mask] = math.log(1 / 3)                     # sigmoid^-1(0.25): c = 0.3 + 1.2 * 0.25 = 0.6
                self.log_damp[mask] = math.log(0.15)                       # a = 0.1 + 0.15 = 0.25
        if selective:
            self.dt_proj = nn.Linear(d, heads)
            nn.init.normal_(self.dt_proj.weight, std=0.02)
            nn.init.constant_(self.dt_proj.bias, math.log(math.e - 1))

        self.mlp = nn.Identity() if nomlp else MLPBlock(d)

    def _wave(self, lin, x):
        B, T, _ = x.shape
        z = lin(x).view(B, T, self.H, self.K, self.P, 2)
        z = torch.complex(z[..., 0], z[..., 1]) / math.sqrt(self.K)
        return z if self.polar else z.squeeze(-1)                   # (B, T, H, K[, 2])

    def _modal_demod(self, q, k):
        """wdemod / mpilot on the base waves (before harmonic features, which then inherit the rotation)."""
        m = self.mod_ids
        assert m is not None and m.shape == q.shape[:2], "set layer.mod_ids (B, T) before forward"
        if self.wdemod:
            ph = torch.polar(torch.exp(self.demod_loggain), self.demod_theta)        # (5, H, K)
            q, k = q * ph[m], k * ph[m]
        if self.mpilot:
            B, T, H, K = q.shape
            ia, ib = (m == 3), (m == 4)
            n_p = ia[0].sum().item()
            if n_p == 0:                                                             # no pilot: no-op
                return q, k
            assert bool((ia.sum(1) == n_p).all()) and bool((ib.sum(1) == n_p).all()), \
                "mpilot needs the same number of pilot A / pilot B tokens in every sequence"
            qa, qb = q[ia].view(B, n_p, H, K), q[ib].view(B, n_p, H, K)
            c = (qb * qa.conj()).sum(1)                                              # (B, H, K)
            rot = (c / (c.abs() + 1e-6)).conj()
            # causal: B queries must come after both pilots (checked once, on the first sequence)
            last_pilot = torch.nonzero(ia[0] | ib[0]).max()
            is_b = (m == 2)
            assert not bool(is_b[0, :last_pilot + 1].any()), "B tokens before the pilot pair"
            q = torch.where(is_b[..., None, None], q * rot[:, None], q)
        return q, k

    def _lognoise(self, z):
        """log of a multiplicative noise factor exp(amp * n1 + i * phase * n2)."""
        return torch.complex(self.amp_noise * torch.randn(z.shape, device=z.device),
                             self.phase_noise * torch.randn(z.shape, device=z.device))

    def _harm(self, z, scale=True):
        """Second-harmonic features: modes plus all pairwise products (sum-frequency waves)."""
        pair = z[..., self.iu] * z[..., self.ju]
        return torch.cat([z, pair * self.pw if scale else pair], dim=-1)

    def _delta_read(self, q, k, v, lam, xc):
        """Error-correcting write: cancel what the memory returns for k_t, then write the correction.
        Physically: inject an anti-wave that destructively interferes with the stale content."""
        B, T = k.shape[:2]
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)                # unit-norm keys keep the update stable
        beta = torch.sigmoid(self.beta_proj(xc))                     # (B, T, H)
        vc = v.to(k.dtype)
        h = torch.zeros(B, self.H, self.dv, k.shape[-1], dtype=k.dtype, device=k.device)
        ys = []
        for t in range(T):
            h = lam[:, t, :, None, :] * h
            r = (h * k[:, t, :, None, :].conj()).sum(-1)             # what the memory currently says
            h = h + beta[:, t, :, None, None] * (vc[:, t] - r)[..., None] * k[:, t, :, None, :]
            ys.append((h * q[:, t, :, None, :].conj()).sum(-1))
        return torch.stack(ys, dim=1)                               # (B, T, H, dv)

    def _near_field_sep(self, v, xn, xw):
        """Pole-zero near field with its own r-dim addressing and token-dependent zeros (see __init__)."""
        B, T, W, H = v.shape[0], v.shape[1], self.pz, self.H
        qn = self.nf_q(xn).view(B, T, H, -1)
        kn = self.nf_k(xw).view(B, T, H, -1)
        qn = qn / (qn.norm(dim=-1, keepdim=True) + 1e-6)
        kn = kn / (kn.norm(dim=-1, keepdim=True) + 1e-6)
        kp = F.pad(kn, (0, 0, 0, 0, W - 1, 0))
        vp = F.pad(v, (0, 0, 0, 0, W - 1, 0))
        kl = torch.stack([kp[:, W - 1 - j:W - 1 - j + T] for j in range(W)], 2)   # (B, T, W, H, r)
        vl = torch.stack([vp[:, W - 1 - j:W - 1 - j + T] for j in range(W)], 2)   # (B, T, W, H, dv)
        sc = (qn[:, :, None] * kl).sum(-1)                                   # cosine score (B, T, W, H)
        b = self.nf_b(xn).view(B, T, W, H)                                   # token-dependent zeros
        return ((sc * b)[..., None] * vl).sum(2)

    def _near_field(self, q, k, v):
        """Pole-zero near field: W learned zeros on the content-addressed lags 0..W-1 (see __init__)."""
        T, W = q.shape[1], self.pz
        qr = torch.view_as_real(q)                                           # (B, T, H, K, 2), real arithmetic
        kr = torch.view_as_real(k)
        qr = qr / (qr.square().sum((-1, -2), keepdim=True).sqrt() + 1e-6)
        kr = kr / (kr.square().sum((-1, -2), keepdim=True).sqrt() + 1e-6)
        kp = F.pad(kr, (0, 0, 0, 0, 0, 0, W - 1, 0))                         # W-1 zero tokens in front
        vp = F.pad(v, (0, 0, 0, 0, W - 1, 0))
        kl = torch.stack([kp[:, W - 1 - j:W - 1 - j + T] for j in range(W)], 2)   # (B, T, W, H, K, 2)
        vl = torch.stack([vp[:, W - 1 - j:W - 1 - j + T] for j in range(W)], 2)   # (B, T, W, H, dv)
        q0, q1 = qr[:, :, None, ..., 0], qr[:, :, None, ..., 1]
        sre = (q0 * kl[..., 0] + q1 * kl[..., 1]).sum(-1)                    # Re <q, k_{t-j}>  (B, T, W, H)
        if self.harmonic:
            sim = (q0 * kl[..., 1] - q1 * kl[..., 0]).sum(-1)
            sc = sre + sre * sre - sim * sim                                 # Re(s + s^2)
        else:
            sc = sre
        return ((sc * self.pz_b)[..., None] * vl).sum(2)

    def _near_values(self, v, xc):
        """Content-independent near field: lags 1..W of the value stream (see __init__)."""
        T, W = v.shape[1], self.nf
        vp = F.pad(v, (0, 0, 0, 0, W, 0))
        vl = torch.stack([vp[:, W - j:W - j + T] for j in range(1, W + 1)], 2)   # (B, T, W, H, dv)
        c = self.nf_c.view(1, 1, W, self.H)
        if self.nf_tok:
            c = c + self.nf_tok_proj(xc).view(v.shape[0], T, W, self.H)
        return (c[..., None] * vl).sum(2)

    def _polar_read(self, q, k, v, lam, xc):
        """Each mode carries a Jones vector (2 polarizations). A token-controlled waveplate
        U = R(a) diag(e^{i d/2}, e^{-i d/2}) R(-a) acts on the polarization of every mode."""
        B, T = k.shape[:2]
        a, dl = self.wp_proj(xc).view(B, T, self.H, 2).unbind(-1)
        c, s = torch.cos(a), torch.sin(a)
        R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(k.dtype)
        Dg = torch.diag_embed(torch.stack([torch.polar(torch.ones_like(dl), dl / 2),
                                           torch.polar(torch.ones_like(dl), -dl / 2)], -1))
        U = R @ Dg @ R.transpose(-1, -2)                             # (B, T, H, 2, 2)
        A = lam[..., None, None] * U[:, :, :, None]                  # (B, T, H, K, 2, 2)
        src = v.to(k.dtype)[..., :, None, None] * k[..., None, :, :] # (B, T, H, dv, K, 2)
        h = complex_scan_mat(A[:, :, :, None], src)
        return (h * q.conj()[..., None, :, :]).sum((-1, -2))         # (B, T, H, dv)

    def forward(self, x):
        B, T, D = x.shape
        xn = self.norm(x)
        xc = self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)            # causal short conv

        # Delayed write: the pair (key, value) is written from the window that ends one token earlier,
        # so a write made when the next token arrives is not mixed with that token (e.g. a query that
        # asks for the pair written in the same step). Gates and dt still read the current window xc.
        xw = F.pad(xc, (0, 0, 1, 0))[:, :T] if self.dwrite else xc
        q, k = self._wave(self.q, xn), self._wave(self.k, xw)                   # (B, T, H, K)
        if self.phase_keys:
            # Pure phase waves: every mode has the same amplitude, information is only in the phase.
            # Random phase patterns are nearly orthogonal (crosstalk ~ 1/sqrt(K)).
            k = k / (k.abs() + 1e-6) / math.sqrt(self.K)
        v = self.v(xw).view(B, T, self.H, self.dv)

        speed, damp = torch.exp(self.log_speed), torch.exp(self.log_damp)
        if self.cq:
            damp = (speed * torch.exp(self.log_damp_iq))[:, None]
        if self.nb:
            speed = torch.where(self.nb_mask, 0.3 + 1.2 * torch.sigmoid(self.log_speed), speed)
            damp = torch.where(self.nb_mask[:, None], 0.1 + damp, damp)
        omega = speed[:, None] * self.kk + self.omega_corr                      # (H, K)
        if self.selective:
            dt = F.softplus(self.dt_proj(xc))[..., None]                        # (B, T, H, 1)
        else:
            dt = torch.ones(B, T, self.H, 1, device=x.device)
        loglam = torch.complex(-dt * damp, dt * omega).expand(B, T, self.H, self.K)  # (B, T, H, K)

        if self.qknorm:
            g = torch.exp(self.log_qk_gain)[:, None]                           # (H, 1)
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-6) * g
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6) * g
        if self.wdemod or self.mpilot:
            q, k = self._modal_demod(q, k)
        if self.qkbias:
            # Mamba-3-style head bias on the base waves (B/C bias): a learned constant added to every query and
            # key, so part of each score is a content-independent decayed average of the values.
            q = q + torch.complex(self.q_bias[0], self.q_bias[1])
            k = k + torch.complex(self.k_bias[0], self.k_bias[1])
        if self.rf:
            # Rotating-frame fast path (exact for tied damping; no hardware-noise injection).
            g = torch.sigmoid(self.wg_proj(xc)) if self.wgate else torch.ones(B, T, self.H, device=x.device)
            harm = (self.iu, self.ju, self.pw) if self.harmonic else None
            a_t = damp[:, 0] * 2 * torch.sigmoid(self.dda_proj(xc)) if self.dda else damp[:, 0]
            rfk = dict(harm=harm, chunk=self.rf_chunk, compile=self.rf_compile)
            if self.trap:
                lam = torch.sigmoid(self.trap_proj(xc))                         # (B, T, H), 0.5 at init
                at = a_t if a_t.dim() == 3 else a_t.expand_as(dt[..., 0])
                step = torch.exp(torch.complex(-at[..., None] * dt, omega * dt))          # lam_t per base mode
                kprev = F.pad(k, (0, 0, 0, 0, 1, 0))[:, :T] * step
                vprev = F.pad(v, (0, 0, 0, 0, 1, 0))[:, :T]
                gprev = F.pad(g, (0, 0, 1, 0))[:, :T]
                y = rotframe_resonance_real(q, k, g * lam, v, dt[..., 0], a_t, omega, **rfk) \
                    + rotframe_resonance_real(q, kprev, gprev * (1 - lam), vprev, dt[..., 0], a_t, omega, **rfk)
            else:
                y = rotframe_resonance_real(q, k, g, v, dt[..., 0], a_t, omega, **rfk)
            if self.pz:
                y = y + (self._near_field_sep(v, xn, xw) if self.pz_sep else self._near_field(q, k, v))
            if self.nf:
                y = y + self._near_values(v, xc)
            if self.dskip:
                scale = self.Dskip
                if self.dskip_mem:
                    scale = scale * self.skip_mask
                if self.dskip_tok:
                    scale = scale + self.dskip_tok_proj(xc)
                y = y + scale[:, None] * v if scale.dim() == 1 else y + scale[..., None] * v
                if self.dskip_win:
                    for lag in range(1, 4):
                        vlag = F.pad(v, (0, 0, 0, 0, lag, 0))[:, :T]
                        y = y + self.Dlag[lag - 1][:, None] * vlag
            Dv = self.H * self.dv
            y = y.reshape(B, T, Dv) if self.nogn else self.out_norm(y.reshape(B * T, Dv)).view(B, T, Dv)
            x = x + self.out(y if self.nogate else y * F.silu(self.gate(xn)))
            return self.mlp(x)
        if self.detune > 0 or self.extra_damp > 0:
            dw = self.detune * torch.randn(B, 1, self.H, self.K, device=x.device)   # fixed per sequence
            loglam = loglam + torch.complex(-dt * self.extra_damp, dt * dw)
        if self.dac_bits:
            levels = 2 ** (self.dac_bits - 1) - 1
            scale = torch.maximum(k.real.abs(), k.imag.abs()).amax(dim=-1, keepdim=True).clamp_min(1e-8)
            k = torch.complex(torch.round(k.real / scale * levels), torch.round(k.imag / scale * levels)) \
                * (scale / levels)
        if self.gain_err > 0:
            k = k * torch.exp(self.gain_err * torch.randn(B, 1, self.H, self.K, device=x.device))
        if self.amp_noise > 0 or self.phase_noise > 0:
            loglam = loglam + self._lognoise(loglam)
            k = k * torch.exp(self._lognoise(k))

        if self.harmonic:
            # Sum-frequency waves: feature (i, j) rotates/decays with lambda_i * lambda_j.
            q, k = self._harm(q), self._harm(k)
            loglam = torch.cat([loglam, loglam[..., self.iu] + loglam[..., self.ju]], dim=-1)
        if self.wgate:
            k = k * torch.sigmoid(self.wg_proj(xc))[..., None]                  # write strength per head
        if self.pilot:
            Kf = self.K
            vp = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)            # pilot channel
            y1 = chunked_resonance(q[..., :Kf], k[..., :Kf], vp, loglam[..., :Kf], chunk=self.chunk, complex_out=True)
            p = y1[..., -1]                                                     # (B, T, H) pilot readout
            ph = p / (p.abs() + 1e-6)
            y = (y1[..., :-1] * ph.conj()[..., None]).real
            pos = [ph.real, ph.imag]
            if self.harmonic:
                y2 = chunked_resonance(q[..., Kf:], k[..., Kf:], vp, loglam[..., Kf:], chunk=self.chunk, complex_out=True)
                p2 = y2[..., -1]
                ph2 = p2 / (p2.abs() + 1e-6)
                y = y + (y2[..., :-1] * ph2.conj()[..., None]).real
                pos += [ph2.real, ph2.imag]
            else:
                pos += [torch.zeros_like(ph.real)] * 2
            Dv = self.H * self.dv
            y = y.reshape(B, T, Dv) if self.nogn else self.out_norm(y.reshape(B * T, Dv)).view(B, T, Dv)
            x = x + self.out(y if self.nogate else y * F.silu(self.gate(xn))) + self.pilot_pos(torch.cat(pos, -1))
            return self.mlp(x)
        fast = not (self.polar or self.delta or self.whiten or self.huygens or self.legacy_scan)
        lam = None if fast else torch.exp(loglam)

        if self.polar:
            y = self._polar_read(q, k, v, lam, xc)
        elif self.delta:
            y = self._delta_read(q, k, v, lam, xc)
        elif fast:
            y = chunked_resonance(q, k, v, loglam, chunk=self.chunk, exclude_self=self.rbw)
        else:
            src = v[..., :, None].to(k.dtype) * k[..., None, :]                 # (B, T, H, dv, F)
            h = complex_scan(lam[..., None, :], src)
            if self.rbw:
                h = h - src                                                     # drop own write
            if self.whiten:
                # Least-squares (whitened) readout: y = h C^{-1} conj(q), C = sum conj(k) k^T with the
                # same rotation/decay. Removes shared crosstalk directions before reading.
                C = complex_scan(lam.conj()[..., :, None] * lam[..., None, :],
                                 k.conj()[..., :, None] * k[..., None, :])       # (B, T, H, F, F)
                Fd = k.shape[-1]
                eye = torch.eye(Fd, dtype=C.dtype, device=C.device)
                eps = torch.exp(self.log_eps).to(C.dtype)[:, None, None] * eye
                sol = torch.linalg.solve(C + eps, q.conj().unsqueeze(-1)).squeeze(-1)
                y = (h * sol[..., None, :]).sum(-1)
            else:
                y = (h * q.conj()[..., None, :]).sum(-1)                        # resonance readout
        for _ in range(self.huygens):
            # Huygens step: the retrieved wave re-radiates as a secondary source. Projecting it back
            # through the medium gives k_hat ~ matching key + residual crosstalk; the refined query
            # reinforces the coherent (matching) component and the crosstalk partly cancels.
            k_hat = (h * y.conj()[..., None]).sum(-2)                           # (B, T, H, K)
            k_hat = k_hat / (k_hat.norm(dim=-1, keepdim=True) + 1e-6)
            if self.phase_keys:
                k_hat = k_hat / (k_hat.abs() + 1e-6) / math.sqrt(self.K)
            else:
                k_hat = k_hat * q.norm(dim=-1, keepdim=True)
            beta = torch.sigmoid(self.huygens_mix)[:, None]                     # (H, 1)
            q = (1 - beta) * q + beta * k_hat
            y = (h * q.conj()[..., None, :]).sum(-1)
        if not torch.is_floating_point(y):
            y = y.real
        if self.gain_err > 0:
            y = y * torch.exp(self.gain_err * torch.randn(B, 1, 1, 1, device=x.device))
        if self.det_noise > 0:
            y = y + self.det_noise * y.detach().pow(2).mean().sqrt() * torch.randn_like(y)
        Dv = self.H * self.dv
        y = y.reshape(B, T, Dv) if self.nogn else self.out_norm(y.reshape(B * T, Dv)).view(B, T, Dv)
        x = x + self.out(y if self.nogate else y * F.silu(self.gate(xn)))
        return self.mlp(x)


class LRULayer(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023): fixed, input-independent complex decay."""

    def __init__(self, d, n=64, r_min=0.9, r_max=0.999, max_phase=math.pi, conv=0):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1) if conv else None
        u1, u2 = torch.rand(n), torch.rand(n)
        nu = -0.5 * torch.log(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2)
        theta = u2 * max_phase
        self.nu_log = nn.Parameter(torch.log(nu))
        self.theta_log = nn.Parameter(torch.log(theta))
        self.gamma_log = nn.Parameter(0.5 * torch.log(-torch.expm1(-2 * nu)))
        self.B = nn.Linear(d, 2 * n)
        self.Cout = nn.Linear(2 * n, d)
        self.n = n
        self.mlp = MLPBlock(d)

    def forward(self, x):
        Bsz, T, _ = x.shape
        xn = self.norm(x)
        if self.conv is not None:                                   # same short causal conv as ResonanceLayer
            xn = xn + self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        lam = torch.polar(torch.exp(-torch.exp(self.nu_log)), torch.exp(self.theta_log))
        b = self.B(xn).view(Bsz, T, self.n, 2)
        b = torch.complex(b[..., 0], b[..., 1]) * torch.exp(self.gamma_log)
        h = complex_scan(lam.expand(Bsz, T, -1), b)
        x = x + self.Cout(torch.cat([h.real, h.imag], dim=-1))
        return self.mlp(x)


class LinearAttnLayer(nn.Module):
    """Linear-attention baselines in exactly the same block as ResonanceLayer (norm, short causal conv,
    q from the normalized input, k/v/gates from the conv output, GroupNorm, SiLU gate, MLP). Only the
    memory update differs. Real-valued state of size dv x N per head.

        based   Based (Arora et al. 2024) Taylor feature map phi(x) = [1, x, x x^T / sqrt 2], no decay.
                The sliding-window attention of the original Based is left out: at these lengths it
                would see the whole sequence and turn the model into a Transformer.
        mamba2  Mamba-2 / SSD (Dao & Gu 2024): scalar, input-dependent decay per head.
        gla     Gated Linear Attention (Yang et al. 2024): input-dependent decay per key dimension.
        gdn     Gated DeltaNet (Yang et al. 2025): scalar decay + delta-rule write, L2-normalized q, k.
    """

    def __init__(self, d, kind, heads=4, n=88, conv=4):
        super().__init__()
        assert kind in ("based", "mamba2", "gla", "gdn")
        self.kind, self.H, self.dv = kind, heads, d // heads
        if kind == "based":
            # feature dim f -> 1 + f + f(f+1)/2; f = 12 gives 91, about the 88 reals of the harmonic model
            f = 12
            iu, ju = torch.triu_indices(f, f)
            self.register_buffer("iu", iu)
            self.register_buffer("ju", ju)
            self.register_buffer("pw", torch.where(iu == ju, 1.0 / math.sqrt(2.0), 1.0))
            self.n = f
        else:
            self.n = n
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.q = nn.Linear(d, heads * self.n)
        self.k = nn.Linear(d, heads * self.n)
        self.v = nn.Linear(d, d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.out_norm = nn.GroupNorm(heads, d)
        if kind in ("mamba2", "gdn"):
            self.dt_proj = nn.Linear(d, heads)
            nn.init.normal_(self.dt_proj.weight, std=0.02)
            nn.init.constant_(self.dt_proj.bias, math.log(math.e - 1))
            self.log_A = nn.Parameter(torch.log(torch.logspace(-3, -0.5, heads)))
        if kind == "gla":
            self.alpha_proj = nn.Linear(d, heads * self.n)
        if kind == "gdn":
            self.beta_proj = nn.Linear(d, heads)
        self.mlp = MLPBlock(d)
        self.legacy_scan = False
        self.fast = True                                                    # decay_attention_real (2026-12-13)

    def _taylor(self, x):
        x = x / math.sqrt(math.sqrt(self.n))                          # keeps <phi(q), phi(k)> ~ 1 + qk/sqrt(n) + ...
        pair = x[..., self.iu] * x[..., self.ju] * self.pw
        return torch.cat([torch.ones_like(x[..., :1]), x, pair], dim=-1)

    def forward(self, x):
        B, T, D = x.shape
        xn = self.norm(x)
        xc = self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        q = self.q(xn).view(B, T, self.H, self.n)
        k = self.k(xc).view(B, T, self.H, self.n)
        v = self.v(xc).view(B, T, self.H, self.dv)
        if self.kind == "based":
            q, k = self._taylor(q), self._taylor(k)
            a = torch.ones(B, T, self.H, 1, 1, device=x.device)
        elif self.kind == "mamba2":
            a = torch.exp(-F.softplus(self.dt_proj(xc)) * torch.exp(self.log_A))[..., None, None]
        elif self.kind == "gla":
            a = torch.exp(F.logsigmoid(self.alpha_proj(xc)).view(B, T, self.H, self.n) / 16)[..., None, :]
        if self.kind == "gdn":
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            alpha = torch.exp(-F.softplus(self.dt_proj(xc)) * torch.exp(self.log_A))   # (B, T, H)
            beta = torch.sigmoid(self.beta_proj(xc))
        if self.kind == "gdn" and self.fast:
            global _gdn_compiled
            if _gdn_compiled is None and x.is_cuda:
                _gdn_compiled = torch.compile(gated_delta_chunk, dynamic=False)
            fn = _gdn_compiled if x.is_cuda else gated_delta_chunk
            y = fn(q, k, v, beta, torch.log(alpha.clamp_min(1e-30)))                # exact chunked form
        elif self.kind == "gdn":
            h = torch.zeros(B, self.H, self.dv, self.n, device=x.device)
            ys = []
            for t in range(T):
                h = alpha[:, t, :, None, None] * h
                r = (h * k[:, t, :, None, :]).sum(-1)
                h = h + beta[:, t, :, None, None] * (v[:, t] - r)[..., None] * k[:, t, :, None, :]
                ys.append((h * q[:, t, :, None, :]).sum(-1))
            y = torch.stack(ys, dim=1)
        elif self.legacy_scan:
            h = complex_scan(a, v[..., :, None] * k[..., None, :])                     # (B, T, H, dv, N)
            y = (h * q[..., None, :]).sum(-1)
        else:
            # Same memory-light chunked form as ResonanceLayer (real decay -> zero imaginary part).
            loga = torch.log(a.clamp_min(1e-30)).squeeze(-2)                  # (B, T, H, 1|N)
            if self.fast:
                y = decay_attention_real(q, k, v, loga)                        # exact, real, compiled
            else:
                Fd = k.shape[-1]
                loga = loga.expand(B, T, self.H, Fd)
                y = chunked_resonance(q.to(torch.cfloat), k.to(torch.cfloat), v,
                                      torch.complex(loga, torch.zeros_like(loga)))
        y = self.out_norm(y.reshape(B * T, D)).view(B, T, D)
        x = x + self.out(y * F.silu(self.gate(xn)))
        return self.mlp(x)


def _rotate_half(x, ang):
    """NeoX-style rotation: dims i and i + n/2 form a pair rotated by ang[..., i] (n/2 angles)."""
    n2 = x.shape[-1] // 2
    a, b = x[..., :n2], x[..., n2:2 * n2]
    c, s_ = torch.cos(ang), torch.sin(ang)
    return torch.cat([a * c - b * s_, a * s_ + b * c, x[..., 2 * n2:]], dim=-1)


class SelectiveRopeLayer(nn.Module):
    """Selective RoPE on GLA (Movahedi et al., ICLR 2026; arXiv 2511.17388, Sec. 3.3/4.1 and official code),
    in the shared block shell. GLA gate gk = logsigmoid(W x)/16 per key dim (as our GLA baseline); input-
    dependent angle phi_t = W_up W_down l2norm(x_t) (low rank), causal depthwise conv (width 4) on phi,
    angle_t[r] = tau_r * sum_{s<=t} phi_s[r] with fixed tau_r = 500000^(-2r/n); q and k rotated (NeoX pairs).
    """

    def __init__(self, d, heads=4, n=88, conv=4, rank=32):
        super().__init__()
        self.H, self.n, self.dv = heads, n, d // heads
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.q, self.k = nn.Linear(d, heads * n), nn.Linear(d, heads * n)
        self.v, self.gate, self.out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.alpha_proj = nn.Linear(d, heads * n)
        self.out_norm = nn.GroupNorm(heads, d)
        r = min(rank, d // heads)
        self.phi_down = nn.Linear(d // heads, r, bias=False)                 # per-head input chunk (shared W)
        self.phi_up = nn.Linear(r, n // 2, bias=False)
        self.phi_conv = nn.Conv1d(heads * (n // 2), heads * (n // 2), 4, groups=heads * (n // 2), padding=3, bias=False)
        self.register_buffer("tau", 500000.0 ** (-2 * torch.arange(n // 2, dtype=torch.float32) / n))
        self.mlp = MLPBlock(d)

    def forward(self, x):
        B, T, D = x.shape
        xn = self.norm(x)
        xc = self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        q = self.q(xn).view(B, T, self.H, self.n)
        k = self.k(xc).view(B, T, self.H, self.n)
        v = self.v(xc).view(B, T, self.H, self.dv)
        xh = F.normalize(xn.view(B, T, self.H, self.dv), dim=-1)
        phi = self.phi_up(self.phi_down(xh)).reshape(B, T, -1)                  # (B, T, H*n/2)
        phi = self.phi_conv(phi.transpose(1, 2))[..., :T].transpose(1, 2).view(B, T, self.H, self.n // 2)
        ang = torch.cumsum(phi.float(), dim=1) * self.tau                     # fp32 cumulative angles
        q, k = _rotate_half(q, ang), _rotate_half(k, ang)
        loga = (F.logsigmoid(self.alpha_proj(xc)).view(B, T, self.H, self.n) / 16)
        y = decay_attention_real(q, k, v, loga)
        y = self.out_norm(y.reshape(B * T, D)).view(B, T, D)
        x = x + self.out(y * F.silu(self.gate(xn)))
        return self.mlp(x)


class Mamba3Layer(nn.Module):
    """Mamba-3 SISO (Lahoti et al., ICLR 2026; arXiv 2603.15569, Sec. 3 and official mamba3.py) in the shared
    block shell. Per head: h_t = a_t h_{t-1} + beta_t B~_{t-1} x_{t-1}^T + gamma_t B~_t x_t^T, y_t = C~_t^T h_t + D x_t,
    a_t = exp(dt_t A_t), A_t = -f(u_A) data-dependent (f(u) = 1+u for u>=0, 1/(1-u) else), dt = softplus(. + dt_bias),
    gamma = lam dt, beta = (1-lam) dt a_t, lam = sigmoid(u_lam) (exponential-trapezoidal rule).
    B, C: RMSNorm + per-head bias (init 1); half of the state dims are rotated by data-dependent RoPE with
    angle_t = sum_{s<=t} dt_s * pi * tanh(theta_s) (angles shared across heads, scaled by each head's dt).
    Mamba-3 drops the short conv; conv=0 here reproduces that, conv>0 keeps the shell's conv for k/v.
    """

    def __init__(self, d, heads=4, n=88, conv=0):
        super().__init__()
        self.H, self.n, self.dv = heads, n, d // heads
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1) if conv > 0 else None
        self.Bp, self.Cp = nn.Linear(d, n, bias=False), nn.Linear(d, n, bias=False)     # ngroups = 1
        self.B_norm, self.C_norm = nn.RMSNorm(n, eps=1e-5), nn.RMSNorm(n, eps=1e-5)
        self.B_bias, self.C_bias = nn.Parameter(torch.ones(heads, n)), nn.Parameter(torch.ones(heads, n))
        self.n_ang = n // 4                                                   # rope_fraction 0.5 -> n/2 dims
        self.theta = nn.Linear(d, self.n_ang, bias=False)
        self.dd = nn.Linear(d, 3 * heads)                                     # dd_dt, dd_A, trap per head
        dt0 = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))      # inverse softplus
        self.Dskip = nn.Parameter(torch.ones(heads))
        self.v, self.gate, self.out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out_norm = nn.GroupNorm(heads, d)
        self.mlp = MLPBlock(d)

    def forward(self, x):
        B, T, D = x.shape
        H, n = self.H, self.n
        xn = self.norm(x)
        xc = xn if self.conv is None else self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        Bm = self.B_norm(self.Bp(xc))[:, :, None] + self.B_bias                # (B, T, H, n)
        Cm = self.C_norm(self.Cp(xn))[:, :, None] + self.C_bias
        xv = self.v(xc).view(B, T, H, self.dv)
        u_dt, u_A, u_l = self.dd(xn).view(B, T, H, 3).unbind(-1)
        dt = F.softplus(u_dt + self.dt_bias)
        A = -torch.where(u_A >= 0, 1 + u_A, 1 / (1 - u_A.clamp(max=0))).clamp_min(1e-4)
        lam = torch.sigmoid(u_l)
        loga = dt * A                                                         # (B, T, H) log decay
        ang = torch.cumsum(dt[..., None] * math.pi * torch.tanh(self.theta(xn))[:, :, None], dim=1)  # (B,T,H,n/4)
        # rotate the first n/2 dims (NeoX pairs within that half); the rest stay real
        half = n // 2
        Bm = torch.cat([_rotate_half(Bm[..., :half], ang), Bm[..., half:]], -1)
        Cm = torch.cat([_rotate_half(Cm[..., :half], ang), Cm[..., half:]], -1)
        gamma = (lam * dt)[..., None]
        beta = ((1 - lam) * dt * torch.exp(loga))[..., None]
        Bprev = F.pad(Bm, (0, 0, 0, 0, 1, 0))[:, :T]                          # B~_{t-1}
        xprev = F.pad(xv, (0, 0, 0, 0, 1, 0))[:, :T]
        la = loga[..., None]                                                  # scalar decay per head
        y = decay_attention_real(Cm, Bm * gamma, xv, la) + decay_attention_real(Cm, Bprev * beta, xprev, la)
        y = y + self.Dskip[:, None] * xv
        y = self.out_norm(y.reshape(B * T, D)).view(B, T, D)
        x = x + self.out(y * F.silu(self.gate(xn)))
        return self.mlp(x)


def stack_hidden(model, x):
    """Residual stream after the sequence layers, before the final norm.

    skiplayer keeps the original free scalar from the residual two layers back.
    skiptanh keeps that source and bounds the scalar with tanh.
    skippure keeps the free scalar and reads the block output two layers back,
    before that block's own cross-layer add.
    skipbound adds a bounded channel gate from the block output two layers back,
    taken before that block's own cross-layer add, so a later skip cannot re-inject
    an already amplified bypass. tanh keeps every channel gain inside (-1, 1).
    """
    if getattr(model, "pos", None) is not None:
        x = x + model.pos[: x.shape[1]]
    layers = model.layers if hasattr(model, "layers") else model.blocks
    skip = getattr(model, "layer_skip", None)
    gate = getattr(model, "skip_gate", None)
    mode = getattr(model, "skip_mode", None)
    older, pure = [], []
    for i, layer in enumerate(layers):
        if gate is not None or mode == "pure":
            y = layer(x)
            pure.append(y)
            if i >= 2:
                if gate is not None:
                    y = y + torch.tanh(gate[i]) * pure[i - 2]
                elif skip is not None:
                    y = y + skip[i] * pure[i - 2]
            x = y
        else:
            src = older[-2] if len(older) >= 2 else None
            older.append(x)
            x = layer(x)
            if src is not None and skip is not None:
                gain = torch.tanh(skip[i]) if mode == "tanh" else skip[i]
                x = x + gain * src
    return x


class RecurrentLM(nn.Module):
    def __init__(self, vocab, d, layers, final_norm=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d) if final_norm else nn.Identity()   # _nofn: linear readout (analog crossbar)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        x = stack_hidden(self, self.embed(tokens))
        return self.head(self.norm(x))


class TransformerLM(nn.Module):
    def __init__(self, vocab, d, n_layers, max_len, heads=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        T = tokens.shape[1]
        x = self.embed(tokens) + self.pos[:T]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=tokens.device)
        x = self.encoder(x, mask=mask, is_causal=True)
        return self.head(self.norm(x))


def apply_rope(x, base=10000.0):
    """Rotary position embedding on (B, heads, T, head_dim)."""
    T, hd = x.shape[-2], x.shape[-1]
    inv = base ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv     # (T, hd/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class AttnBlock(nn.Module):
    def __init__(self, d, heads, rope, conv, window=0):
        super().__init__()
        self.h, self.rope = heads, rope
        self.window = window          # >0: sliding-window causal attention (KV cache of `window` tokens)
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1) if conv else None
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = MLPBlock(d)

    def forward(self, x):
        B, T, D = x.shape
        xn = self.norm(x)
        if self.conv is not None:                                   # same short causal conv as ResonanceLayer
            xn = xn + self.conv(xn.transpose(1, 2))[..., :T].transpose(1, 2)
        q, k, v = self.qkv(xn).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.rope:
            q, k = apply_rope(q), apply_rope(k)
        if self.window:
            i = torch.arange(T, device=x.device)
            allow = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return self.mlp(x)


class TransformerVariantLM(nn.Module):
    """Transformer baseline with options: rope (else learned absolute positions), short conv, width."""

    def __init__(self, vocab, d, n_layers, max_len, heads=4, rope=False, conv=0, window=0):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = None if rope else nn.Parameter(torch.randn(max_len, d) * 0.02)
        self.blocks = nn.ModuleList([AttnBlock(d, heads, rope, conv, window) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens):
        x = self.embed(tokens)
        if self.pos is not None:
            x = x + self.pos[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


MODEL_NAMES = ["transformer", "lru","wave_fixed", "wave_linear", "wave_nonlinear",
               "resonance_fixed", "resonance", "resonance_slow"]


def build_model(name, vocab, d=64, n_layers=2, max_len=512, heads=4, **wave_kw):
    if name.endswith("_skiplayer") and not name.startswith("resonance"):
        # Control rows only (e.g. mamba3_skiplayer, gdn_skiplayer): a published baseline plus ResoMemo's cross-layer
        # skip (scalar per layer, residual two layers back, zero at init). The baselines themselves stay as published.
        model = build_model(name[:-len("_skiplayer")], vocab, d, n_layers, max_len, heads, **wave_kw)
        model.layer_skip = nn.Parameter(torch.zeros(n_layers))
        return model
    if name == "transformer":
        return TransformerLM(vocab, d, n_layers, max_len, heads=heads)
    if name.startswith("transformer_"):
        # transformer_[abs|rope][_conv][_w<width>][_l<layers>][_win<W>], e.g. transformer_rope_conv_w128
        parts = name.split("_")[1:]
        w, nl = d, n_layers
        for p in parts:
            if p.startswith("w") and p[1:].isdigit():
                w = int(p[1:])
            if p.startswith("l") and p[1:].isdigit():
                nl = int(p[1:])
        cw = next((int(p[2:]) for p in parts if p.startswith("cv") and p[2:].isdigit()), 4)
        conv = cw if ("conv" in parts or any(p.startswith("cv") and p[2:].isdigit() for p in parts)) else 0
        # _win<W>: sliding-window attention (state-matched control: KV cache of W tokens per layer)
        win = next((int(p[3:]) for p in parts if p.startswith("win") and p[3:].isdigit()), 0)
        return TransformerVariantLM(vocab, w, nl, max_len, heads=heads, rope="rope" in parts, conv=conv, window=win)
    # baselines: <kind>[_n<key dim>][_cv<conv width>], e.g. mamba2_cv2, gla_n180 (key dim 180 = state of harmonic K=12)
    bparts = name.split("_")
    if bparts[0] in ("based", "mamba2", "gla", "gdn") and all(
            (p.startswith("cv") and p[2:].isdigit()) or (p.startswith("n") and p[1:].isdigit()) for p in bparts[1:]):
        cw = next((int(p[2:]) for p in bparts[1:] if p.startswith("cv")), 4)
        nk = next((int(p[1:]) for p in bparts[1:] if p.startswith("n")), 88)
        return RecurrentLM(vocab, d, [LinearAttnLayer(d, bparts[0], heads=heads, n=nk, conv=cw) for _ in range(n_layers)])
    if bparts[0] in ("srope", "mamba3") and all(
            (p.startswith("cv") and p[2:].isdigit()) or (p.startswith("n") and p[1:].isdigit()) for p in bparts[1:]):
        # srope[_n<keydim>][_cv<w>] (Selective RoPE on GLA), mamba3[_n<state>][_cv<w>] (Mamba-3 SISO, no conv default)
        nk = next((int(p[1:]) for p in bparts[1:] if p.startswith("n")), 88)
        if bparts[0] == "srope":
            cw = next((int(p[2:]) for p in bparts[1:] if p.startswith("cv")), 4)
            return RecurrentLM(vocab, d, [SelectiveRopeLayer(d, heads=heads, n=nk, conv=cw) for _ in range(n_layers)])
        cw = next((int(p[2:]) for p in bparts[1:] if p.startswith("cv")), 0)
        return RecurrentLM(vocab, d, [Mamba3Layer(d, heads=heads, n=nk, conv=cw) for _ in range(n_layers)])
    if name in ("lru", "lru_conv"):
        conv = 4 if name == "lru_conv" else 0
        return RecurrentLM(vocab, d, [LRULayer(d, conv=conv) for _ in range(n_layers)])
    if name.startswith("resonance"):
        # resonance[_fixed|_slow][_k<modes>][_phase][_huygens[<n>]], e.g. resonance_slow_phase_huygens2
        # robustness flags: _wg (write gate), _qkn (unit-norm q/k waves), _rbw (read-before-write),
        # _robust (= _wg_qkn), _dw (delayed write), _cv<n> (conv width), e.g. resonance_slow_h2_k8_robust_cv2
        parts = name.split("_")[1:]
        kw = dict(selective="fixed" not in parts, max_speed=0.01 if "slow" in parts else 0.3,
                  phase_keys="phase" in parts, delta="delta" in parts, harmonic="h2" in parts,
                  whiten="white" in parts, polar="polar" in parts, tied="tied" in parts,
                  wgate="wg" in parts, qknorm="qkn" in parts, rbw="rbw" in parts,
                  dwrite="dw" in parts, nogn="nogn" in parts, nogate="nogate" in parts, nomlp="nomlp" in parts,
                  dtie="dtie" in parts or "rf" in parts, rf="rf" in parts,
                  cofreq="cof" in parts, pilot="pilot" in parts,
                  trap="trap" in parts or "m3" in parts, dda="dda" in parts or "m3" in parts,
                  dskip="dskip" in parts or "m3" in parts,
                  dskip_mem="dskipmem" in parts, dskip_tok="dskiptok" in parts,
                  dskip_win="dskipwin" in parts, qkbias="qkb" in parts,
                  pz=next((int(p[2:].lstrip("s")) for p in parts if p.startswith("pz") and p[2:].lstrip("s").isdigit()), 0),
                  pz_sep=32 if any(p.startswith("pzs") and p[3:].isdigit() for p in parts) else 0,
                  cq="cq" in parts,
                  nb=next((int(p[2:]) for p in parts if p.startswith("nb") and p[2:].isdigit()), 0),
                  nf=next((int(p[2:]) for p in parts if p.startswith("nf") and p[2:].isdigit()), 0),
                  nf_tok="nft" in parts,
                  wgate_mlp="wgmlp" in parts, wdemod="wd" in parts, mpilot="mpilot" in parts)
        kw.setdefault("heads", heads)
        if "robust" in parts:                                    # shorthand: write gate + q/k norm
            kw.update(wgate=True, qknorm=True)
        if "wgmlp" in parts:
            kw.update(wgate=True)
        # local: non-recall plasticity under resonator constraints (no attention layers).
        # Packs Mamba-3/GLA-style per-token controls that stay on the rf path:
        #   trap  = exponential-trapezoidal / Δ-style write
        #   dda   = data-dependent damping
        #   wgmlp = stronger write gate
        #   dskiptok + dskipwin = token-wise D skip and short value-lag bypass
        if "local" in parts:
            kw.update(trap=True, dda=True, dskip=True, dskip_tok=True, dskip_win=True,
                      wgate=True, wgate_mlp=True)
        for p in parts:
            if p.startswith("k") and p[1:].isdigit():
                kw["modes"] = int(p[1:])
            if p.startswith("huygens"):
                kw["huygens"] = int(p[7:] or 1)
            if p.startswith("cv") and p[2:].isdigit():
                kw["conv"] = int(p[2:])                          # short-conv width, e.g. _cv2
            if p.startswith("hd") and p[2:].isdigit():
                kw["heads"] = int(p[2:])                         # number of heads, e.g. _hd1
            if p.startswith("dv") and p[2:].isdigit():
                kw["vdim"] = int(p[2:])                          # value channels per head, e.g. _dv2
            if p.startswith("c") and p[1:].replace(".", "", 1).isdigit():
                kw["fixed_speed"] = float(p[1:])                 # e.g. resonance_h2_k8_c0.005
        # hybN: every N-th layer is causal RoPE attention (Griffin / Jamba style). Resonance layers keep
        # content recall; attention layers cover short-range / non-recall modeling that fixed-state
        # recurrence underfits on FineWeb-scale language modelling.
        hyb = next((int(p[3:]) for p in parts if p.startswith("hyb") and p[3:].isdigit()), 0)
        attn_conv = kw.get("conv", 0)
        layers = []
        for i in range(n_layers):
            if hyb and (i + 1) % hyb == 0:
                layers.append(AttnBlock(d, kw["heads"], rope=True, conv=attn_conv))
            else:
                layers.append(ResonanceLayer(d, **kw))
        model = RecurrentLM(vocab, d, layers, final_norm="nofn" not in parts)
        if hyb:
            model.hybrid_period = hyb
        if "skipbound" in parts:
            # Channel gate from the block output two layers back. Zero at init, gain in (-1, 1).
            model.skip_gate = nn.Parameter(torch.zeros(n_layers, d))
        elif "skiptanh" in parts:
            # Same source as skiplayer. tanh bounds the scalar gain inside (-1, 1). Zero at init.
            model.layer_skip = nn.Parameter(torch.zeros(n_layers))
            model.skip_mode = "tanh"
        elif "skippure" in parts:
            # Free scalar, source is the block output two layers back. Zero at init.
            model.layer_skip = nn.Parameter(torch.zeros(n_layers))
            model.skip_mode = "pure"
        elif "skiplayer" in parts:
            # Depth skip from the residual two layers back. Zero at init, so the block residual is unchanged.
            model.layer_skip = nn.Parameter(torch.zeros(n_layers))
        return model
    flags = {
        "wave_fixed": dict(selective=False, nonlinear=False),     # ablation: no content-dependent resonance
        "wave_linear": dict(selective=True, nonlinear=False),
        "wave_nonlinear": dict(selective=True, nonlinear=True),
    }
    if name not in flags:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return RecurrentLM(vocab, d, [WaveLayer(d, **wave_kw, **flags[name]) for _ in range(n_layers)])
