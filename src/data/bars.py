"""1-min Binance klines -> 10-min bars (END-time labelled), log returns, rolling RV.

Conventions
- 1-min raw rows carry `open_time`; a 1-min bar opened at t covers [t, t+1min) and closes at t+1min.
- A 10-min bar labelled T covers (T-10min, T]; its close is the close of the 1-min bar opened at T-1min.
- r_T = log(C_T / C_{T-10min}).
- RV_T = sum_{k=0}^{143} r_{T-k}^2  (backward-looking, no reset at date boundaries); NaN until 144 returns exist.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BAR, BARS_PER_DAY


def load_1m(raw_dir: Path, coin: str) -> pd.DataFrame:
    df = pd.read_parquet(Path(raw_dir) / f"{coin}.parquet", columns=["open_time", "close", "volume"])
    return df.sort_values("open_time").reset_index(drop=True)


def to_10min(df1m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """10-min bars with END time in [start, end]: close, volume, number of zero-volume 1-min bars.

    Bars that are not fully covered by 10 one-minute rows are NaN.
    """
    s = df1m.set_index(df1m["open_time"] + pd.Timedelta("1min"))  # index = 1-min bar END time
    g = s.resample(BAR, closed="right", label="right")
    out = pd.DataFrame({
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "zero_vol_1m": g["volume"].agg(lambda v: int((v == 0).sum())),
        "n_1m": g["close"].count(),
    })
    grid = pd.date_range(start, end, freq=BAR)
    out = out.reindex(grid)
    out.loc[out["n_1m"] != 10, ["close", "volume"]] = np.nan
    out.index.name = "time"
    return out


def log_returns(close: pd.DataFrame) -> pd.DataFrame:
    return np.log(close).diff()


def rolling_rv(ret: pd.DataFrame, window: int = BARS_PER_DAY) -> pd.DataFrame:
    return (ret ** 2).rolling(window, min_periods=window).sum()


def build_panel(raw_dir: Path, coins, study_start: pd.Timestamp, study_end: pd.Timestamp) -> dict:
    """Wide (time x coin) frames over END times in (study_start, study_end].

    The close at study_start itself is used only to form the first return and is then dropped.
    """
    bars = {c: to_10min(load_1m(raw_dir, c), study_start, study_end) for c in coins}
    close = pd.DataFrame({c: b["close"] for c, b in bars.items()})
    ret = log_returns(close).iloc[1:]
    panel = {
        "close": close.iloc[1:],
        "ret": ret,
        "rv": rolling_rv(ret),
        "volume": pd.DataFrame({c: b["volume"] for c, b in bars.items()}).iloc[1:],
        "zero_vol_1m": pd.DataFrame({c: b["zero_vol_1m"] for c, b in bars.items()}).iloc[1:],
    }
    # Daily RV of UTC date D = sum of r^2 over bars ending in (D 00:00, D+1 00:00] = rv at D+1 00:00.
    rv = panel["rv"]
    midnight = rv.index[(rv.index.hour == 0) & (rv.index.minute == 0)]
    daily = rv.loc[midnight].copy()
    daily.index = (midnight - pd.Timedelta("1D")).tz_localize(None).normalize()
    daily.index.name = "date"
    panel["rv_daily"] = daily.dropna(how="all")
    return panel
