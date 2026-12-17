"""Evaluation-day subsets (paper Sec. 4.4, 5.4, 5.5). All functions take evaluation days (tz-naive dates =
Target_Date = date of the 00:00 origin) and return boolean masks / labels on them."""
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, TARGET_COIN
from src.eval.cojump import daily_intensity
from src.eval.metrics import qlike

COJUMP_TOP = 0.20          # Co-jump QLIKE: days with I_d at or above the 80th percentile of the evaluation days


def cojump_intensity(days: pd.DatetimeIndex) -> np.ndarray:
    return daily_intensity()["I"].reindex(days).to_numpy()


def cojump_metrics(days, y, yhat, top: float = COJUMP_TOP) -> dict:
    """Overall QLIKE, Co-jump QLIKE (top `top` share of I_d) and Co-jump Weighted Loss (eq. 22)."""
    I = cojump_intensity(pd.DatetimeIndex(days))
    l = qlike(y, yhat)
    top_mask = I >= np.quantile(I, 1 - top)
    return {"Overall QLIKE": l.mean(), "Co-jump QLIKE": l[top_mask].mean(),
            "Co-jump Weighted Loss": float((I * l).sum() / I.sum()), "n_cojump_days": int(top_mask.sum())}


def high_vol_mask(actual: np.ndarray, q: float) -> np.ndarray:
    """RV >= q-quantile of the actual RV over the evaluation days (Table 7)."""
    return actual >= np.quantile(actual, q)


def bull_bear(days: pd.DatetimeIndex) -> np.ndarray:
    """Eq. (23): 'bull' if the BTC price at 00:00 UTC of the target day exceeds its 20-day moving average
    (the 00:00 prices of that day and the 19 days before), else 'bear'."""
    close = pd.read_parquet(PROCESSED_DIR / "close_10min.parquet")[TARGET_COIN]
    mid = close[(close.index.hour == 0) & (close.index.minute == 0)]
    mid.index = mid.index.tz_localize(None)
    ma = mid.rolling(20, min_periods=20).mean()
    p, m = mid.reindex(days).to_numpy(), ma.reindex(days).to_numpy()
    assert np.isfinite(m).all()
    return np.where(p > m, "bull", "bear")
