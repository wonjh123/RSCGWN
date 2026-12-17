"""Co-jump detection on 1-min returns (paper Sec. 4.4, eq. 21-22).

Per coin i and 1-min return r_s (bar opened at s, closing at s + 1 min):
  sigma2_s = (1 / mu1^2) (1 / w) sum_{u=s-w}^{s-1} |r_u| |r_{u-1}|,  mu1 = sqrt(2 / pi), w = 60   (bipower, eq. 21)
  jump    : |r_s| > theta * sigma_s, theta = 4
Co-jump minute: >= 3 of the 10 coins jump in the same minute.
Co-jump bin: a 10-min bin (the bins of the 10-min panel) that contains at least one co-jump minute.
Daily intensity I_d = number of co-jump bins of UTC date d (bins ending in (d 00:00, d+1 00:00], i.e. the
same 24 h as the evaluation target of the origin d 00:00).

Usage: python -m src.eval.cojump   -> data/processed/cojump_daily.parquet (also built on first use)
"""
import numpy as np
import pandas as pd

from src.config import COINS, PROCESSED_DIR, RAW_1M_DIR, STUDY_END, STUDY_START

W_BPV, THETA, MIN_COINS = 60, 4.0, 3
MU1 = np.sqrt(2 / np.pi)
OUT = PROCESSED_DIR / "cojump_daily.parquet"


def jump_flags(close: pd.Series, w: int = W_BPV, theta: float = THETA) -> pd.Series:
    """close indexed by 1-min open_time (contiguous minutes) -> bool jump flag per return (index = open_time)."""
    r = np.log(close).diff()
    a = r.abs()
    prod = a * a.shift(1)                                                   # |r_u||r_{u-1}|
    sigma2 = prod.rolling(w, min_periods=w).mean().shift(1) / MU1 ** 2      # u = s-w .. s-1
    return (a > theta * np.sqrt(sigma2)).fillna(False)


def cojump_minutes() -> pd.Series:
    """Number of coins jumping in each 1-min bar of the study period (index = open_time)."""
    lo = STUDY_START - pd.Timedelta("3h")                                    # warm-up for the BPV window
    flags = {}
    for c in COINS:
        df = pd.read_parquet(RAW_1M_DIR / f"{c}.parquet", columns=["open_time", "close"])
        s = df.set_index("open_time")["close"].sort_index()
        s = s[(s.index >= lo) & (s.index < STUDY_END)]
        assert (s.index.to_series().diff().iloc[1:] == pd.Timedelta("1min")).all(), f"{c}: missing minutes"
        flags[c] = jump_flags(s)
    n = pd.DataFrame(flags).fillna(False).sum(axis=1)
    return n[n.index >= STUDY_START]


def daily_intensity(rebuild: bool = False) -> pd.DataFrame:
    """DataFrame indexed by date (tz-naive, = Target_Date): I (co-jump bins), cojump_minutes."""
    if OUT.exists() and not rebuild:
        return pd.read_parquet(OUT)
    n = cojump_minutes()
    co = n[n >= MIN_COINS]
    bins = co.index.floor("10min")                                           # bin [b, b+10m) ends at b + 10m
    days = pd.Series(bins).dt.tz_localize(None).dt.normalize()
    df = pd.DataFrame({"bin": bins, "day": days.to_numpy()})
    I = df.drop_duplicates("bin").groupby("day").size()
    m = df.groupby("day").size()
    all_days = pd.date_range(STUDY_START.tz_localize(None), (STUDY_END - pd.Timedelta("1min")).tz_localize(None).normalize())
    out = pd.DataFrame({"I": I.reindex(all_days, fill_value=0), "cojump_minutes": m.reindex(all_days, fill_value=0)})
    out.index.name = "date"
    out.to_parquet(OUT)
    return out


if __name__ == "__main__":
    d = daily_intensity(rebuild=True)
    print(d["I"].describe())
    print(f"max {d['I'].max()} bins/day; written {OUT}")
