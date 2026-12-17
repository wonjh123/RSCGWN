"""Tests of equal predictive accuracy (paper Sec. 5.1, Table 6).

Diebold-Mariano on the daily loss differential d_t = L(reference)_t - L(other)_t (negative statistic = lower
loss for the reference model), Newey-West HAC long-run variance with Bartlett weights and lag floor(n^(1/3)),
Harvey-Leybourne-Newbold small-sample correction for horizon h = 1 and Student-t(n - 1) p-values.
Wilcoxon signed-rank test on the same pairs (two-sided). p-values are Holm-corrected within a block.
"""
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (d[l:] @ d[:-l]) / n
    return v


def dm_hln(loss_ref: np.ndarray, loss_other: np.ndarray, h: int = 1) -> tuple[float, float]:
    d = np.asarray(loss_ref, float) - np.asarray(loss_other, float)
    n = len(d)
    lag = int(np.floor(n ** (1 / 3)))
    dm = d.mean() / np.sqrt(newey_west_lrv(d, lag) / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return float(hln), float(p)


def wilcoxon(loss_ref: np.ndarray, loss_other: np.ndarray) -> tuple[float, float]:
    r = stats.wilcoxon(loss_ref, loss_other, alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def holm(p: list[float]) -> np.ndarray:
    return multipletests(p, method="holm")[1]
