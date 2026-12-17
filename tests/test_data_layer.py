"""Data-layer checks: 10-min panel vs values recomputed directly from raw 1-min klines."""
import numpy as np
import pandas as pd
import pytest

from src.config import BARS_PER_DAY, COINS, PROCESSED_DIR, RAW_1M_DIR, STUDY_END, STUDY_START
from src.data.bars import build_panel

CHECK_COINS = ["BTC", "XLM", "SUI"]  # target, most zero-volume bars, latest listing
RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def panel():
    names = ["close", "ret", "rv", "volume", "zero_vol_1m"]
    p = {n: pd.read_parquet(PROCESSED_DIR / f"{n}_10min.parquet") for n in names}
    p["rv_daily"] = pd.read_parquet(PROCESSED_DIR / "rv_daily.parquet")
    return p


@pytest.fixture(scope="module")
def raw_close():
    """Series per coin: 1-min close indexed by the 1-min bar END time (open_time + 1min)."""
    out = {}
    for c in CHECK_COINS:
        df = pd.read_parquet(RAW_1M_DIR / f"{c}.parquet", columns=["open_time", "close"])
        out[c] = pd.Series(df["close"].to_numpy(), index=df["open_time"] + pd.Timedelta("1min"))
    return out


def direct_ret(raw: pd.Series, t: pd.Timestamp) -> float:
    return float(np.log(raw[t] / raw[t - pd.Timedelta("10min")]))


def direct_rv(raw: pd.Series, t: pd.Timestamp) -> float:
    ends = [t - k * pd.Timedelta("10min") for k in range(BARS_PER_DAY)]
    return float(sum(direct_ret(raw, e) ** 2 for e in ends))


def sample_times(index, n, valid_from=None):
    idx = index if valid_from is None else index[index >= valid_from]
    return idx[RNG.choice(len(idx), size=n, replace=False)]


def test_index_and_columns(panel):
    for name in ["close", "ret", "rv", "volume", "zero_vol_1m"]:
        df = panel[name]
        assert list(df.columns) == COINS
        assert str(df.index.tz) == "UTC"
        assert df.index[0] == STUDY_START + pd.Timedelta("10min")
        assert df.index[-1] == STUDY_END
        assert (df.index.to_series().diff().iloc[1:] == pd.Timedelta("10min")).all()
    assert len(panel["ret"]) == 789 * BARS_PER_DAY        # 2023-05-04 .. 2025-06-30 (paper Sec. 4.1)
    assert not panel["ret"].isna().any().any()


def test_close_is_last_1min_close(panel, raw_close):
    for c in CHECK_COINS:
        for t in sample_times(panel["close"].index, 200):
            assert panel["close"].at[t, c] == raw_close[c][t]


def test_returns_match_raw(panel, raw_close):
    for c in CHECK_COINS:
        for t in sample_times(panel["ret"].index, 200):
            assert panel["ret"].at[t, c] == pytest.approx(direct_ret(raw_close[c], t), rel=1e-9, abs=1e-15)


def test_rv_matches_raw(panel, raw_close):
    rv = panel["rv"]
    first_valid = STUDY_START + BARS_PER_DAY * pd.Timedelta("10min")
    assert rv.index[~rv.isna().any(axis=1)][0] == first_valid
    assert rv.loc[: first_valid - pd.Timedelta("10min")].isna().all().all()
    for c in CHECK_COINS:
        for t in sample_times(rv.index, 30, valid_from=first_valid):
            assert rv.at[t, c] == pytest.approx(direct_rv(raw_close[c], t), rel=1e-10)


def test_rv_crosses_date_boundary(panel, raw_close):
    """Rolling RV is not reset at midnight: RV at 06:00 includes the previous day's bars."""
    t = pd.Timestamp("2024-03-10 06:00", tz="UTC")
    assert panel["rv"].at[t, "BTC"] == pytest.approx(direct_rv(raw_close["BTC"], t), rel=1e-10)


def test_daily_rv(panel, raw_close):
    daily, rv = panel["rv_daily"], panel["rv"]
    assert daily.index[0] == pd.Timestamp("2023-05-04") and daily.index[-1] == pd.Timestamp("2025-06-30")
    assert len(daily) == 789
    for d in daily.index[RNG.choice(len(daily), 20, replace=False)]:
        day_end = pd.Timestamp(d, tz="UTC") + pd.Timedelta("1D")
        for c in CHECK_COINS:
            assert daily.at[d, c] == rv.at[day_end, c]
            assert daily.at[d, c] == pytest.approx(direct_rv(raw_close[c], day_end), rel=1e-10)


def test_zero_volume_counts(panel):
    z = panel["zero_vol_1m"].loc["2023-05-04 00:10":]
    assert z["BTC"].sum() == 0
    assert z["XLM"].sum() > 25000  # ~2.5% of minutes; relevant for 1-min BPV / jumps


def test_future_perturbation_does_not_change_past(tmp_path):
    """Randomly perturbing raw data after cutoff X leaves every panel value at times <= X unchanged."""
    coins = ["BTC", "SUI"]
    cutoff = pd.Timestamp("2024-11-20 13:40", tz="UTC")
    for c in coins:
        df = pd.read_parquet(RAW_1M_DIR / f"{c}.parquet")
        after = (df["open_time"] + pd.Timedelta("1min")) > cutoff
        noise = np.exp(RNG.normal(0, 0.01, after.sum()))
        df.loc[after, "close"] = df.loc[after, "close"] * noise
        df.loc[after, "volume"] = RNG.uniform(0, 100, after.sum())
        df.to_parquet(tmp_path / f"{c}.parquet", index=False)
    clean = build_panel(RAW_1M_DIR, coins, STUDY_START, STUDY_END)
    dirty = build_panel(tmp_path, coins, STUDY_START, STUDY_END)
    for name in ["close", "ret", "rv", "volume"]:
        pd.testing.assert_frame_equal(clean[name].loc[:cutoff], dirty[name].loc[:cutoff])
        assert not clean[name].loc[cutoff + pd.Timedelta("10min"):].equals(
            dirty[name].loc[cutoff + pd.Timedelta("10min"):])
