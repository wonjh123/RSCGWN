"""Batched GPU graph measures over rolling windows of 10-min log returns.

All functions take `w`: (G, N, W) tensor of G windows, N coins, W returns (oldest -> newest).
Each returns raw (G, N, N) matrices with zero diagonal.

Direction convention for causal graphs: A[i, j] = influence of source i on target j
(row = source, column = target), i.e. the GWN propagation direction x_j <- sum_i x_i A[i, j].
RSE graphs are symmetric (entropy of d_ij = r_i - r_j equals that of d_ji).
"""
import math
from itertools import permutations

import torch
from scipy.stats import f as f_dist

LN2 = math.log(2.0)


# ---------------------------------------------------------------- helpers
def entropy_from_counts(counts: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Shannon entropy in bits; rows with zero total count give 0."""
    total = counts.sum(dim, keepdim=True)
    p = counts / total.clamp_min(1)
    return -torch.special.xlogy(p, p).sum(dim) / LN2


def _pairs_upper(n: int, device):
    iu = torch.triu_indices(n, n, offset=1, device=device)
    return iu[0], iu[1]


def _symmetric_from_pairs(vals: torch.Tensor, n: int, ii, jj) -> torch.Tensor:
    out = torch.zeros(vals.shape[0], n, n, dtype=vals.dtype, device=vals.device)
    out[:, ii, jj] = vals
    out[:, jj, ii] = vals
    return out


# --------------------------------------------------------------- RSE group
def ordinal_patterns(x: torch.Tensor, m: int = 3, tau: int = 1) -> torch.Tensor:
    """(..., L) -> (..., L-(m-1)tau) pattern ids in [0, m!). Ties ranked by time order (stable sort)."""
    idx = torch.arange(m, device=x.device) * tau
    span = (m - 1) * tau
    emb = torch.stack([x[..., k: x.shape[-1] - span + k] for k in idx.tolist()], dim=-1)
    order = torch.sort(emb, dim=-1, stable=True).indices
    code = (order * (m ** torch.arange(m, device=x.device))).sum(-1)
    lut = torch.full((m ** m,), -1, dtype=torch.long, device=x.device)
    for pid, perm in enumerate(permutations(range(m))):
        lut[sum(p * m ** k for k, p in enumerate(perm))] = pid
    return lut[code]


def _pattern_counts(pat: torch.Tensor, n_pat: int) -> torch.Tensor:
    c = torch.zeros(*pat.shape[:-1], n_pat, dtype=torch.float64, device=pat.device)
    return c.scatter_add_(-1, pat, torch.ones_like(pat, dtype=torch.float64))


def permutation_entropy(d: torch.Tensor, m: int = 3, tau: int = 1) -> torch.Tensor:
    """d: (S, L) -> (S,) PE in bits (not divided by log2 m!)."""
    return entropy_from_counts(_pattern_counts(ordinal_patterns(d, m, tau), math.factorial(m)))


def attention_entropy(d: torch.Tensor) -> torch.Tensor:
    """Entropy (bits) of the distribution of intervals between successive strict local extrema.
    Fewer than two extrema -> 0."""
    S, L = d.shape
    mid, left, right = d[:, 1:-1], d[:, :-2], d[:, 2:]
    peak = ((mid > left) & (mid > right)) | ((mid < left) & (mid < right))  # positions 1..L-2
    pos = torch.arange(1, L - 1, device=d.device).expand(S, -1)
    last = torch.where(peak, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    prev = torch.cat([torch.full((S, 1), -1, device=d.device, dtype=last.dtype), last[:, :-1]], dim=1)
    valid = peak & (prev >= 0)
    interval = torch.where(valid, pos - prev, torch.zeros_like(pos))
    hist = torch.zeros(S, L, dtype=torch.float64, device=d.device)
    hist.scatter_add_(1, interval, valid.double())
    hist[:, 0] = 0  # bucket 0 collects invalid positions
    return entropy_from_counts(hist)


def gnole(d: torch.Tensor, m: int = 3, tau: int = 1) -> torch.Tensor:
    """Global node out-link entropy of the ordinal-pattern transition network (self-loops removed).
    GNOLE = sum_a p(a) * H(P(a -> .)), p(a) = pattern frequency, P row-normalised off-diagonal transitions."""
    n_pat = math.factorial(m)
    pat = ordinal_patterns(d, m, tau)
    trans = pat[:, :-1] * n_pat + pat[:, 1:]
    W = _pattern_counts(trans, n_pat * n_pat).view(-1, n_pat, n_pat)
    W = W * (1 - torch.eye(n_pat, dtype=W.dtype, device=W.device))
    h = entropy_from_counts(W, dim=-1)  # (S, n_pat)
    freq = _pattern_counts(pat, n_pat)
    freq = freq / freq.sum(-1, keepdim=True)
    return (freq * h).sum(-1)


def rse_graphs(w: torch.Tensor, m: int = 3, tau: int = 1) -> dict:
    """PE / AE / GNOLE of d_ij = r_i - r_j for i<j, mirrored to (G, N, N)."""
    G, N, L = w.shape
    ii, jj = _pairs_upper(N, w.device)
    d = (w[:, ii, :] - w[:, jj, :]).reshape(-1, L)  # (G*P, L)
    P = ii.numel()
    return {
        "pe": _symmetric_from_pairs(permutation_entropy(d, m, tau).view(G, P), N, ii, jj),
        "ae": _symmetric_from_pairs(attention_entropy(d).view(G, P), N, ii, jj),
        "gnole": _symmetric_from_pairs(gnole(d, m, tau).view(G, P), N, ii, jj),
    }


# ---------------------------------------------------------------- Granger
def granger_f_stats(w: torch.Tensor, max_lag: int = 12) -> list:
    """F statistics of the SSR F-test (statsmodels `ssr_ftest`) for every lag k = 1..max_lag.

    For lag k (n = W - k observations): restricted y_t ~ 1 + y_{t-1..t-k};
    unrestricted adds x_{t-1..t-k}.  F = ((SSR_r - SSR_u)/k) / (SSR_u/(n - 2k - 1)).
    Returns list of (G, N_target, N_source) float64 tensors (diagonal undefined).
    """
    w = w.double()
    w = (w - w.mean(-1, keepdim=True)) / w.std(-1, keepdim=True).clamp_min(1e-300)  # F is affine-invariant
    G, N, W = w.shape
    out = []
    for k in range(1, max_lag + 1):
        n = W - k
        y = w[:, :, k:]                                                     # (G, N, n)
        lags = torch.stack([w[:, :, k - l: W - l] for l in range(1, k + 1)], dim=2)  # (G, N, k, n)
        Q = torch.cat([torch.ones(G, 1, n, dtype=w.dtype, device=w.device), lags.reshape(G, N * k, n)], dim=1)
        gram = Q @ Q.transpose(1, 2)                                        # (G, 1+Nk, 1+Nk)
        qy = Q @ y.transpose(1, 2)                                          # (G, 1+Nk, N)
        yy = (y * y).sum(-1)                                                # (G, N)

        def ssr(cols: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            # cols: (P, p) design-column ids into Q; tgt: (P,) target coin ids -> SSR (G, P)
            A = gram[:, cols[:, :, None], cols[:, None, :]]                 # (G, P, p, p)
            b = qy[:, cols, tgt[:, None]]                                   # (G, P, p)
            beta = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
            return yy[:, tgt] - (beta * b).sum(-1)

        own = lambda c: 1 + c * k + torch.arange(k, device=w.device)       # noqa: E731
        tg = torch.arange(N, device=w.device)
        cols_r = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long, device=w.device), own(r)]) for r in range(N)])
        ssr_r = ssr(cols_r, tg)                                             # (G, N)
        pr, pc = torch.meshgrid(tg, tg, indexing="ij")
        mask = pr != pc
        pr, pc = pr[mask], pc[mask]
        cols_u = torch.stack([torch.cat([cols_r[r], own(c)]) for r, c in zip(pr.tolist(), pc.tolist())])
        ssr_u = ssr(cols_u, pr)                                             # (G, P)
        df2 = n - 2 * k - 1
        F = ((ssr_r[:, pr] - ssr_u).clamp_min(0) / k) / (ssr_u.clamp_min(1e-300) / df2)
        mat = torch.zeros(G, N, N, dtype=w.dtype, device=w.device)
        mat[:, pr, pc] = F
        out.append(mat)
    return out


def granger_graph(w: torch.Tensor, max_lag: int = 12, alpha: float = 0.05) -> torch.Tensor:
    """Binary A[i, j] = 1 if source i Granger-causes target j at min_k p_k < alpha.
    min_k p_k < alpha  <=>  F_k > F_crit(alpha; k, n-2k-1) for some k (exact, no p-value evaluation)."""
    W = w.shape[-1]
    hit = None
    for k, F in enumerate(granger_f_stats(w, max_lag), start=1):
        crit = float(f_dist.isf(alpha, k, W - k - 2 * k - 1))
        h = F > crit
        hit = h if hit is None else hit | h
    A = hit.transpose(1, 2).double()  # (target, source) -> (source, target)
    A.diagonal(dim1=1, dim2=2).zero_()
    return A


# ---------------------------------------------------------------- TE / ETE  (paper Appendix A, eq. A.15-A.18)
def equal_width_bins(w: torch.Tensor, n_bins: int = 3) -> torch.Tensor:
    """Eq. (A.15): states 0..n_bins-1 (paper: 1..3) from ONE set of equal-width bins per window, shared by all
    coins: h = (r_max - r_min) / n_bins over every return of every coin in the window,
    x(r) = min(floor((r - r_min) / h), n_bins - 1)."""
    lo = w.amin(dim=(-1, -2), keepdim=True)
    hi = w.amax(dim=(-1, -2), keepdim=True)
    h = (hi - lo) / n_bins
    x = torch.floor((w - lo) / h.clamp_min(1e-300))
    return x.clamp(0, n_bins - 1).long()


def _te_from_counts(c: torch.Tensor, B: int) -> torch.Tensor:
    """c: (..., B*B [x_t, x_t+1], B [y_t]) joint counts -> TE(y -> x) in bits (eq. A.16)."""
    c = c.view(*c.shape[:-2], B, B, B)                                    # a=x_t, b=x_t+1, s=y_t
    n = c.sum((-1, -2, -3), keepdim=True)
    p = c / n
    p_a = p.sum((-1, -2), keepdim=True)
    p_ab = p.sum(-1, keepdim=True)
    p_as = p.sum(-2, keepdim=True)
    ratio = (p * p_a) / (p_ab * p_as).clamp_min(1e-300)
    te = (torch.special.xlogy(p, ratio.clamp_min(1e-300)) * (p > 0)).sum((-1, -2, -3)) / LN2
    return te.clamp_min(0)


def te_ete_graphs(w: torch.Tensor, n_bins: int = 3, n_surrogate: int = 20, fallback: float = 1e-3,
                  generator: torch.Generator | None = None) -> dict:
    """TE with k = l = 1 on the shared equal-width bins (eq. A.15-A.16), A[i, j] = TE_{i -> j}.
    ETE (eq. A.17-A.18): M_s surrogates shuffle the time order of the SOURCE returns r_i;
    ETE = TE - mean(TE_s) if TE - mean(TE_s) > std(TE_s, ddof=1) / sqrt(M_s), else 0.
    If every off-diagonal ETE of a window is 0, the off-diagonal is set to `fallback` (1e-3)."""
    G, N, W = w.shape
    B = n_bins
    b = equal_width_bins(w, B)
    tgt = torch.nn.functional.one_hot(b[:, :, :-1] * B + b[:, :, 1:], B * B).float()  # (G, N, T, B²)
    T = W - 1

    def te(src_states):                                                                # (G, N, W) states
        src_oh = torch.nn.functional.one_hot(src_states[:, :, :-1], B).float()         # x_{i,t}, t < W
        c = torch.einsum("gjta,gitc->gijac", tgt, src_oh).double()                     # (G, src, tgt, B², B)
        return _te_from_counts(c, B)

    eye = torch.eye(N, dtype=torch.bool, device=w.device)
    TE = te(b).masked_fill(eye, 0)
    surr = []
    for _ in range(n_surrogate):
        perm = torch.argsort(torch.rand(G, N, W, device=w.device, generator=generator), dim=-1)
        surr.append(te(torch.gather(b, 2, perm)).masked_fill(eye, 0))
    return {"te": TE, "ete": ete_from_surrogates(TE, torch.stack(surr), fallback)}


def ete_from_surrogates(TE: torch.Tensor, S: torch.Tensor, fallback: float = 1e-3) -> torch.Tensor:
    """eq. (A.17)-(A.18). TE: (G, N, N); S: (M_s, G, N, N) surrogate TEs.
    ETE = TE - mean(S) if TE - mean(S) > std(S, ddof=1) / sqrt(M_s) else 0; all-zero windows -> fallback."""
    Ms = S.shape[0]
    eye = torch.eye(TE.shape[-1], dtype=torch.bool, device=TE.device)
    excess = TE - S.mean(0)
    ETE = torch.where((excess > S.std(0, unbiased=True) / math.sqrt(Ms)) & ~eye, excess, torch.zeros_like(TE))
    empty = (ETE == 0).all(-1).all(-1)
    fb = torch.full_like(ETE[0], fallback).masked_fill(eye, 0.0)
    ETE[empty] = fb
    return ETE


# ---------------------------------------------------------------- normalisation
def normalize_offdiag(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-matrix min-max over off-diagonal entries to [0, 1]; diagonal 0.
    Constant off-diagonal -> 1 if positive else 0."""
    N = A.shape[-1]
    off = ~torch.eye(N, dtype=torch.bool, device=A.device)
    vals = A[:, off]
    mn, mx = vals.min(1).values, vals.max(1).values
    rng = (mx - mn)[:, None, None]
    scaled = (A - mn[:, None, None]) / rng.clamp_min(eps)
    const = torch.where(mx > 0, 1.0, 0.0).to(A.dtype)[:, None, None].expand_as(A)
    out = torch.where(rng > eps, scaled, const)
    return out.masked_fill(~off, 0)


__all__ = ["rse_graphs", "granger_graph", "granger_f_stats", "te_ete_graphs", "normalize_offdiag",
           "permutation_entropy", "attention_entropy", "gnole", "ordinal_patterns", "equal_width_bins",
           "ete_from_surrogates"]
