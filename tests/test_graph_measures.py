"""GPU graph measures vs straightforward reference implementations (numpy loops / statsmodels)."""
import math
from collections import Counter
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
import torch
from statsmodels.tsa.stattools import grangercausalitytests

from src.config import PROCESSED_DIR
from src.graphs.measures import (equal_width_bins, granger_f_stats, granger_graph, normalize_offdiag, rse_graphs,
                                 te_ete_graphs)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W = 144
PERMS = list(permutations(range(3)))


@pytest.fixture(scope="module")
def windows():
    ret = pd.read_parquet(PROCESSED_DIR / "ret_10min.parquet").to_numpy()
    rng = np.random.default_rng(1)
    starts = rng.choice(len(ret) - W, size=6, replace=False)
    return np.stack([ret[s:s + W].T for s in starts])  # (G, N, W)


def H(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c > 0)


def ref_patterns(x):
    return [PERMS.index(tuple(np.argsort(x[t:t + 3], kind="stable"))) for t in range(len(x) - 2)]


def ref_pe(x):
    return H(Counter(ref_patterns(x)))


def ref_ae(x):
    peaks = [t for t in range(1, len(x) - 1)
             if (x[t] > x[t - 1] and x[t] > x[t + 1]) or (x[t] < x[t - 1] and x[t] < x[t + 1])]
    return H(Counter(np.diff(peaks).tolist())) if len(peaks) >= 2 else 0.0


def ref_gnole(x):
    pat = ref_patterns(x)
    Wm = np.zeros((6, 6))
    for a, b in zip(pat[:-1], pat[1:]):
        if a != b:
            Wm[a, b] += 1
    freq = np.bincount(pat, minlength=6) / len(pat)
    h = [H(Counter({j: Wm[a, j] for j in range(6)})) if Wm[a].sum() > 0 else 0.0 for a in range(6)]
    return float((freq * h).sum())


def test_re_graphs_match_reference(windows):
    out = {k: v.cpu().numpy() for k, v in rse_graphs(torch.tensor(windows, device=DEV)).items()}
    G, N, _ = windows.shape
    for g in range(G):
        for i in range(N):
            assert out["pe"][g, i, i] == 0 and out["ae"][g, i, i] == 0 and out["gnole"][g, i, i] == 0
            for j in range(i + 1, N):
                d = windows[g, i] - windows[g, j]
                assert out["pe"][g, i, j] == pytest.approx(ref_pe(d), abs=1e-10)
                assert out["ae"][g, i, j] == pytest.approx(ref_ae(d), abs=1e-10)
                assert out["gnole"][g, i, j] == pytest.approx(ref_gnole(d), abs=1e-10)
                assert out["pe"][g, j, i] == out["pe"][g, i, j]


def test_granger_matches_statsmodels(windows):
    w = windows[:3]
    Fs = [F.cpu().numpy() for F in granger_f_stats(torch.tensor(w, device=DEV), 12)]
    A = granger_graph(torch.tensor(w, device=DEV), 12, 0.05).cpu().numpy()
    G, N, _ = w.shape
    for g in range(G):
        for tgt in range(N):
            for src in range(N):
                if tgt == src:
                    continue
                res = grangercausalitytests(np.column_stack([w[g, tgt], w[g, src]]), maxlag=12)
                pmin = min(res[k][0]["ssr_ftest"][1] for k in range(1, 13))
                for k in (1, 6, 12):
                    assert Fs[k - 1][g, tgt, src] == pytest.approx(res[k][0]["ssr_ftest"][0], rel=1e-6)
                if abs(pmin - 0.05) > 1e-6:
                    assert A[g, src, tgt] == float(pmin < 0.05), (g, src, tgt, pmin)


def ref_bins(window):
    """Paper eq. (A.15): one set of 3 equal-width bins over all returns of all coins in the window, 0-based."""
    lo, hi = window.min(), window.max()
    h = (hi - lo) / 3
    return np.minimum(np.floor((window - lo) / h), 2).astype(int)


def ref_te(s, x):
    """TE(src -> tgt), k = l = 1, on precomputed states (eq. A.16)."""
    trip = Counter(zip(x[:-1], x[1:], s[:-1]))
    n = len(x) - 1
    pa = Counter(x[:-1]); pab = Counter(zip(x[:-1], x[1:])); pas = Counter(zip(x[:-1], s[:-1]))
    return max(0.0, sum(c / n * math.log2((c / n) * (pa[a] / n) / ((pab[(a, b)] / n) * (pas[(a, s_)] / n)))
                        for (a, b, s_), c in trip.items()))


def test_te_matches_reference(windows):
    w = torch.tensor(windows[:3], device=DEV)
    b = equal_width_bins(w).cpu().numpy()
    for g in range(3):
        assert np.array_equal(b[g], ref_bins(windows[g]))
    out = te_ete_graphs(w, n_surrogate=10, generator=torch.Generator(device=DEV).manual_seed(0))
    te = out["te"].cpu().numpy()
    for g in range(3):
        st = ref_bins(windows[g])
        for i in range(10):
            for j in range(10):
                expect = 0.0 if i == j else ref_te(st[i], st[j])
                assert te[g, i, j] == pytest.approx(expect, abs=1e-10)


def _synthetic(G, seed, coupling):
    """coin 0 drives coin 1 at lag 1; all other coins independent noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((G, 10, W))
    x[:, 1, 1:] = coupling * x[:, 0, :-1] + np.sqrt(1 - coupling ** 2) * x[:, 1, 1:]
    return torch.tensor(x, device=DEV)


def test_causal_direction_and_size():
    w = _synthetic(64, 0, 0.6)
    A = granger_graph(w).cpu().numpy()
    out = te_ete_graphs(w, n_surrogate=20, generator=torch.Generator(device=DEV).manual_seed(0))
    ete, te = out["ete"].cpu().numpy(), out["te"].cpu().numpy()
    assert A[:, 0, 1].mean() > 0.95 and A[:, 1, 0].mean() < 0.3          # row = source
    assert (ete[:, 0, 1] > 0).mean() > 0.9 and te[:, 0, 1].mean() > te[:, 1, 0].mean()
    null = np.ix_(range(64), range(2, 10), range(2, 10))
    off = ~np.eye(8, dtype=bool)
    assert A[null][:, off].mean() < 0.5                    # min over 12 lags inflates size; just sanity
    assert (ete[:, 0, 1] > 0).mean() > (ete[null][:, off] > 0).mean() + 0.3


def test_ete_properties(windows):
    out = te_ete_graphs(torch.tensor(windows, device=DEV), n_surrogate=20,
                        generator=torch.Generator(device=DEV).manual_seed(0))
    te, ete = out["te"].cpu().numpy(), out["ete"].cpu().numpy()
    eye = np.eye(10, dtype=bool)
    assert (ete >= 0).all() and (ete[:, eye] == 0).all()
    for g in range(len(ete)):
        if np.all(ete[g][~eye] == 1e-3):
            continue  # fallback window
        assert (ete[g] <= te[g] + 1e-12).all()


def test_normalize_offdiag():
    A = torch.tensor([[[0, 2, 4], [6, 0, 2], [3, 5, 0]], [[0, 1e-3, 1e-3], [1e-3, 0, 1e-3], [1e-3, 1e-3, 0]],
                      [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=torch.float64)
    n = normalize_offdiag(A)
    assert torch.allclose(n[0], torch.tensor([[0, 0, 0.5], [1, 0, 0], [0.25, 0.75, 0]], dtype=torch.float64))
    assert torch.allclose(n[1], 1 - torch.eye(3, dtype=torch.float64))
    assert (n[2] == 0).all()


def test_graph_uses_only_its_window(windows):
    """Changing returns after a window's last bar cannot change its graph: compute on a longer
    series, perturb the tail, recompute the windows that end before the perturbation."""
    ret = pd.read_parquet(PROCESSED_DIR / "ret_10min.parquet").to_numpy()[50_000:50_000 + 400].T.copy()
    r = torch.tensor(ret, device=DEV)
    w1 = r.unfold(1, W, 1).permute(1, 0, 2)                # windows ending at 143..399
    r2 = r.clone(); r2[:, 300:] = torch.randn_like(r2[:, 300:]) * 0.01
    w2 = r2.unfold(1, W, 1).permute(1, 0, 2)
    keep = slice(0, 300 - W + 1)                           # windows ending at bar <= 299
    for k in ["pe", "ae", "gnole"]:
        assert torch.equal(rse_graphs(w1)[k][keep], rse_graphs(w2)[k][keep])
    assert torch.equal(granger_graph(w1[keep]), granger_graph(w2[keep]))
    assert not torch.equal(rse_graphs(w1)["pe"][keep.stop:], rse_graphs(w2)["pe"][keep.stop:])


def test_ete_rule_matches_paper():
    """eq. (A.17)-(A.18) on hand-made numbers (M_s = 4)."""
    from src.graphs.measures import ete_from_surrogates
    TE = torch.zeros(2, 3, 3, dtype=torch.float64)
    TE[0, 0, 1], TE[0, 1, 2], TE[0, 2, 0] = 0.30, 0.12, 0.05
    S = torch.zeros(4, 2, 3, 3, dtype=torch.float64)
    S[:, 0, 0, 1] = torch.tensor([0.10, 0.12, 0.08, 0.10])   # mean 0.10, sd 0.0163 -> se 0.0082: 0.20 > se
    S[:, 0, 1, 2] = torch.tensor([0.00, 0.20, 0.00, 0.20])   # mean 0.10, sd 0.1155 -> se 0.0577: 0.02 < se
    S[:, 0, 2, 0] = torch.tensor([0.06, 0.06, 0.06, 0.06])   # excess < 0
    E = ete_from_surrogates(TE, S)
    assert E[0, 0, 1].item() == pytest.approx(0.20)
    assert E[0, 1, 2] == 0 and E[0, 2, 0] == 0
    assert (E[1][~torch.eye(3, dtype=torch.bool)] == 1e-3).all() and (E[1].diagonal() == 0).all()
