"""Single source of truth for origins, targets, input windows and folds. Every model uses this module.

Origin o = END time of the last observed 10-min bar (position p in the 10-min panel).
  input   : bars (o-144, o]          -> panel rows input_rows(p) = p-143 .. p; graphs at the same
                                        timestamps -> graph_rows(p)
  target  : y_o = RV_{o+144} = sum_{k=1}^{144} r^2_{o+k}  -> window (o, o+24h], panel row p+144
Evaluation origins are 00:00 UTC; then y_o = rv_daily[date(o)] and Target_Date = date(o).

Folds (paper Sec. 4.1): 30-day train / 30-day test, step 30, a new model per fold.
  test  : midnight origins D_k, D_k+1d, ..., D_k+29d; the remainder (< 30 days) at the end of the study
          period is appended to the last fold (paper: 25 folds, last fold 37 days, 757 evaluation days)
  train : origins in [max(FIRST_TRAIN_START, D_k - L), D_k - 1d] (purge: o + 24h <= D_k), every 10-min
          bar (stride 1; `stride` > 1 keeps every stride-th bar of the day, 144 = midnight only)
  D_1 = FIRST_TRAIN_START + 30d. FIRST_TRAIN_START = 2023-05-06 00:00, the first midnight origin whose
  144 input bars all carry a valid 24h RV (first valid RV: 2023-05-05 00:00) -> first test day 2023-06-05.

Daily-data setting (paper Sec. 4.2 / 5.6): same targets and test folds; one origin per day (00:00),
  input = the last 30 daily rows, graphs from the last 144 daily returns, train = the 180 days before D_k.
  Only folds with a full 180-day train window of complete inputs are used (paper: 14 folds, 427 days).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import BARS_PER_DAY, COINS, PROCESSED_DIR

H = BARS_PER_DAY        # target horizon (bars)
T_IN = BARS_PER_DAY     # input length (bars), 10-min setting
GRAPH_WINDOW = BARS_PER_DAY  # returns per graph (10-min bars or days)
DAY = pd.Timedelta("1D")
FIRST_TRAIN_START = pd.Timestamp("2023-05-06 00:00", tz="UTC")
TRAIN_DAYS, TEST_DAYS, STEP_DAYS = 30, 30, 30
DAILY_T_IN, DAILY_TRAIN_DAYS = 30, 180


def load_panel():
    ret = pd.read_parquet(PROCESSED_DIR / "ret_10min.parquet")
    rv = pd.read_parquet(PROCESSED_DIR / "rv_10min.parquet")
    assert list(ret.columns) == COINS and ret.index.equals(rv.index)
    return ret, rv


def origin_table(index: pd.DatetimeIndex, rv: pd.DataFrame | None = None) -> pd.DataFrame:
    """All admissible origins: full 144-bar input with valid RV, and a complete 144-bar target window."""
    pos = np.arange(len(index))
    ok = (pos - (T_IN - 1) >= 0) & (pos + H < len(index))
    if rv is not None:
        valid = ~rv.isna().any(axis=1).to_numpy()
        first_valid = int(np.argmax(valid))
        ok &= pos - (T_IN - 1) >= first_valid
    pos = pos[ok]
    o = index[pos]
    midnight = (o.hour == 0) & (o.minute == 0)
    return pd.DataFrame({
        "pos": pos,
        "Origin_Time": o,
        "Target_Start": o,                       # exclusive
        "Target_End": index[pos + H],            # inclusive (= o + 24h)
        "is_midnight": midnight,
        "Target_Date": pd.Series(o.tz_localize(None).normalize(), index=range(len(o))).where(midnight),
    })


@dataclass
class Fold:
    fold: int
    train_start: pd.Timestamp   # first train origin
    train_end: pd.Timestamp     # last train origin (= test_start - 1 day, after purge)
    test_start: pd.Timestamp
    test_end: pd.Timestamp      # last test origin


def make_folds(origins: pd.DataFrame, train_days: int = TRAIN_DAYS) -> list[Fold]:
    last_mid = origins.loc[origins["is_midnight"], "Origin_Time"].max()
    folds, k = [], 1
    test_start = FIRST_TRAIN_START + TRAIN_DAYS * DAY
    while test_start <= last_mid:
        test_end = test_start + (TEST_DAYS - 1) * DAY
        if test_end + TEST_DAYS * DAY > last_mid:   # remainder shorter than a full fold -> merge
            test_end = last_mid
        train_start = max(FIRST_TRAIN_START, test_start - train_days * DAY)
        folds.append(Fold(k, train_start, test_start - DAY, test_start, test_end))
        test_start = test_end + DAY
        k += 1
    return folds


def fold_origins(origins: pd.DataFrame, f: Fold, stride: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = origins["Origin_Time"]
    bar_of_day = (t.dt.hour * 60 + t.dt.minute) // 10
    train = origins[(t >= f.train_start) & (t <= f.train_end) & (bar_of_day % stride == 0)]
    test = origins[(t >= f.test_start) & (t <= f.test_end) & origins["is_midnight"]]
    return train, test


def input_rows(pos: int, t_in: int = T_IN) -> np.ndarray:
    """Panel rows feeding origin at row `pos`: the last t_in rows up to and including pos."""
    return np.arange(pos - t_in + 1, pos + 1)


def graph_rows(pos: int, window: int = GRAPH_WINDOW, t_in: int = T_IN) -> np.ndarray:
    """Rows of a graph array (graph g ends at panel row g + window - 1) aligned with input_rows(pos)."""
    return input_rows(pos, t_in) - (window - 1)


def targets(origins: pd.DataFrame, rv: pd.DataFrame) -> np.ndarray:
    """(n_origins, N) target RV = rv row pos + H."""
    return rv.to_numpy()[origins["pos"].to_numpy() + H]


# ---------------------------------------------------------------- daily-data setting
def daily_panel(ret: pd.DataFrame, rv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows at 00:00 UTC (label = END of the day it summarises), from the first full day of RV.
    daily return = sum of the 144 ten-minute log returns of the day (= close-to-close log return);
    daily RV = rolling 10-min RV at 00:00 (= sum of the same 144 squared returns)."""
    mid = rv.index[(rv.index.hour == 0) & (rv.index.minute == 0)]
    mid = mid[~rv.loc[mid].isna().any(axis=1).to_numpy()]
    r_day = ret.rolling(BARS_PER_DAY, min_periods=BARS_PER_DAY).sum().loc[mid]
    return r_day, rv.loc[mid]


def daily_folds(origins: pd.DataFrame, daily_index: pd.DatetimeIndex) -> list[Fold]:
    """Folds of the 10-min layout that have a full 180-day train window whose every origin has
    30 daily inputs, each with a graph from 144 daily returns."""
    first_ok = daily_index[GRAPH_WINDOW - 1 + DAILY_T_IN - 1]
    out = []
    for f in make_folds(origins, DAILY_TRAIN_DAYS):
        if f.test_start - DAILY_TRAIN_DAYS * DAY >= first_ok:
            out.append(f)
    return out


def reference_target_table(folds: list[int] | None = None) -> pd.DataFrame:
    """Reference long table (Fold, Origin_Time, Target_Start, Target_End, Coin, Actual_RV) of every
    evaluation sample (optionally only `folds`). Every model's output must reproduce these columns exactly."""
    _, rv = load_panel()
    origins = origin_table(rv.index, rv)
    rows = []
    for f in make_folds(origins):
        if folds is not None and f.fold not in folds:
            continue
        _, te = fold_origins(origins, f)
        y = targets(te, rv)
        for ci, c in enumerate(COINS):
            rows.append(pd.DataFrame({"Fold": f.fold, "Origin_Time": te["Origin_Time"].to_numpy(),
                                      "Target_Start": te["Target_Start"].to_numpy(),
                                      "Target_End": te["Target_End"].to_numpy(),
                                      "Coin": c, "Actual_RV": y[:, ci]}))
    return pd.concat(rows, ignore_index=True)
