"""Statistical baselines (paper Sec. 4.3). All predict y_o = RV over (o, o+24h] at midnight origins o, using only
data observed at or before o (features) and data observed before the fold's first test origin (parameters).

Both statistical models use an EXPANDING estimation window: it starts at a fixed date `est_start` and ends at the
fold's test start D_k (10-min setting: the data start; daily setting: 180 days before the first daily test fold,
i.e. the first estimation window equals the deep-learning train window of that setting). Parameters are
re-estimated per fold and kept fixed over the test block.

HAR-RV (eq. 16): RV_{t+144} = b0 + b_d RV_t + b_w mean(RV_t, ..., RV_{t-6 days}) + b_m mean(RV_t, ..., RV_{t-29 days})
  on the 00:00 RV series, OLS on the midnight origins o in [est_start, D_k - 1 day] (targets observed by D_k).
  At the start of the sample the weekly/monthly averages use the days available so far.
  Predictions are floored at the smallest training target (a linear model can go negative).
GARCH(1,1) (eq. 14-15): zero-mean GARCH(1,1), Gaussian QML, on BTC (and every other coin) returns observed in
  (est_start, D_k]: 10-min returns in the 10-min setting (forecast = sum of the 1..144-step variance
  forecasts made at o), daily returns in the daily setting (forecast = 1-step). Returns are divided by their
  estimation-sample std before fitting (scale-equivariant; avoids optimiser stalls) and forecasts rescaled.
  Calibration (eq. 15): c = exp(mean_d[log RV_d - log forecast_d]) over the estimation-sample midnight origins
  whose target is observed by D_k; the test forecast is c x forecast.
Persistence (not in the paper; sanity check of the alignment): y_hat = RV_o.
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from src.config import BARS_PER_DAY

EPS = 1e-6


def har_features(rv: np.ndarray, pos: np.ndarray, step: int = BARS_PER_DAY) -> np.ndarray:
    """(n, N, 3): RV at pos, mean of the last 7 and last 30 daily RVs (rows pos, pos-step, ...; rows <= pos only).
    Days before the first valid RV are skipped (partial averages at the start of the sample)."""
    def avg(days):
        idx = pos[:, None] - step * np.arange(days)[None]                   # (n, days)
        vals = np.where((idx >= 0)[..., None], rv[np.clip(idx, 0, None)], np.nan)
        return np.nanmean(vals, axis=1)
    return np.stack([rv[pos], avg(7), avg(30)], axis=-1)


def persistence(rv: np.ndarray, test_pos: np.ndarray) -> np.ndarray:
    return rv[test_pos]


def _ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def har(rv: np.ndarray, train_pos: np.ndarray, test_pos: np.ndarray, step: int = BARS_PER_DAY) -> np.ndarray:
    """rv: rows indexed so that row pos + step is the RV of the following day (10-min panel: step 144).
    train_pos: midnight estimation origins; returns (n_test, N)."""
    Xtr, Xte = har_features(rv, train_pos, step), har_features(rv, test_pos, step)
    ytr = rv[train_pos + step]
    out = np.empty((len(test_pos), rv.shape[1]))
    for c in range(rv.shape[1]):
        beta = _ols(Xtr[:, c], ytr[:, c])
        out[:, c] = np.maximum(beta[0] + Xte[:, c] @ beta[1:], ytr[:, c].min())
    return out


def _horizon_coefficients(phi: float, horizon: int) -> tuple[float, float]:
    """sum_{h=1}^{H} E_t[s2_{t+h}] = omega * A + B * s2_{t+1}, with
    E_t[s2_{t+h}] = omega * sum_{k<h-1} phi^k + phi^(h-1) * s2_{t+1}, phi = alpha + beta."""
    pw = phi ** np.arange(horizon)                                          # phi^(h-1), h = 1..H
    geo = np.concatenate([[0.0], np.cumsum(pw)[:-1]])                       # sum_{k<h-1} phi^k
    return float(geo.sum()), float(pw.sum())


def garch(ret: pd.DataFrame, est_start: pd.Timestamp, fit_end: pd.Timestamp, cal_origins: pd.DatetimeIndex,
          cal_targets: np.ndarray, test_origins: pd.DatetimeIndex, horizon: int = BARS_PER_DAY
          ) -> tuple[np.ndarray, dict]:
    """ret: returns (index = END time) of the setting (10-min or daily). Parameters from returns in
    (est_start, fit_end]; the variance recursion is run with fixed parameters up to the last test origin.
    cal_origins / cal_targets: estimation-sample midnight origins and their realised next-day RV (n_cal, N).
    -> predictions (n_test, N), {coin: {params, c, convergence_flag}}."""
    last = max(test_origins.max(), cal_origins.max())
    sl = ret.loc[(ret.index > est_start) & (ret.index <= last)]
    est = sl.index <= fit_end
    out = np.empty((len(test_origins), ret.shape[1]))
    info = {}
    for ci, c in enumerate(ret.columns):
        scale = 1.0 / sl.loc[est, c].std()
        y = sl[c] * scale
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y[est], mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
            filt = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fix(res.params)
        om, al, be = (float(res.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
        s2 = filt.conditional_volatility.to_numpy() ** 2                    # Var(y_t | info up to t-1)
        s2_next = pd.Series(om + al * y.to_numpy() ** 2 + be * s2, index=y.index)   # Var(y_{t+1} | t)
        A, B = _horizon_coefficients(al + be, horizon)
        fc = (om * A + B * s2_next) / scale ** 2                            # sum of h-step forecasts made at t
        f_cal = fc.loc[cal_origins].to_numpy()
        ok = (cal_targets[:, ci] > 0) & (f_cal > 0)
        cal = float(np.exp(np.mean(np.log(cal_targets[ok, ci]) - np.log(f_cal[ok]))))
        out[:, ci] = cal * fc.loc[test_origins].to_numpy()
        info[c] = {"params": res.params.to_dict(), "c": cal, "convergence_flag": int(res.convergence_flag),
                   "n_obs": int(est.sum())}
    return out, info
