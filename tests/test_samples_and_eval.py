"""Sanity checks 1-4 and 6 on the shared sample index, the baselines and the result files."""
import numpy as np
import pandas as pd
import pytest

from src.config import COINS, RAW_1M_DIR
from src.config import STUDY_START
from src.data.samples import (DAY, H, daily_folds, daily_panel, fold_origins, graph_rows, input_rows, load_panel,
                              make_folds, origin_table, targets, reference_target_table)
from src.eval.io import RESULTS_DIR, read_predictions
from src.eval.metrics import metric_table
from src.graphs.build_graphs import GRAPH_DIR, load_graph
from src.models.baselines import garch, har_features

RNG = np.random.default_rng(3)


@pytest.fixture(scope="module")
def panel():
    ret, rv = load_panel()
    origins = origin_table(rv.index, rv)
    return ret, rv, origins, make_folds(origins)


@pytest.fixture(scope="module")
def reference():
    return reference_target_table()


def raw_next_day_rv(coin: str, o: pd.Timestamp) -> float:
    """Independent recomputation from raw 1-min klines: sum of squared 10-min log returns over (o, o+24h]."""
    df = pd.read_parquet(RAW_1M_DIR / f"{coin}.parquet", columns=["open_time", "close"])
    close_at_end = pd.Series(df["close"].to_numpy(), index=df["open_time"] + pd.Timedelta("1min"))
    grid = pd.date_range(o, o + DAY, freq="10min")          # 145 closes -> 144 returns after o
    lc = np.log(close_at_end.loc[grid].to_numpy())
    return float(np.sum(np.diff(lc) ** 2))


# ---------------------------------------------------------------- 1. alignment
def test_alignment_against_raw(panel, reference):
    ret, rv, origins, folds = panel
    mids = origins[origins["is_midnight"]]
    picks = list(mids.sample(4, random_state=1).itertuples()) + list(origins.sample(2, random_state=2).itertuples())
    for s in picks:
        o, p = s.Origin_Time, s.pos
        rows = input_rows(p)
        print(f"\norigin {o} | input bars {rv.index[rows[0]]} .. {rv.index[rows[-1]]} "
              f"| target ({s.Target_Start}, {s.Target_End}] | Target_Date {s.Target_Date}")
        assert rv.index[rows[-1]] == o and len(rows) == 144
        assert rv.index[rows[0]] == o - pd.Timedelta(minutes=10 * 143)
        assert s.Target_End == o + DAY and s.Target_Start == o
        y = targets(origins.loc[[s.Index]], rv)[0]
        for ci, c in enumerate(["BTC", "XLM"]):
            assert y[COINS.index(c)] == pytest.approx(raw_next_day_rv(c, o), rel=1e-9)
    # the reference table carries exactly these targets
    r = reference[reference["Coin"] == "BTC"].iloc[::97]
    for row in r.itertuples():
        assert row.Actual_RV == pytest.approx(raw_next_day_rv("BTC", row.Origin_Time), rel=1e-9)
        assert row.Origin_Time.hour == 0 and row.Origin_Time.minute == 0


def test_graph_rows_align_with_inputs(panel):
    if not (GRAPH_DIR / "pe.npz").exists():
        pytest.skip("graphs not built")
    _, rv, origins, _ = panel
    times, _, _ = load_graph("pe")
    for p in origins["pos"].iloc[[0, 1000, -1]]:
        assert times[graph_rows(p)].equals(rv.index[input_rows(p)].as_unit("ns"))


# ---------------------------------------------------------------- 2. persistence guard
def test_persistence_is_not_suspiciously_good():
    if not (RESULTS_DIR / "Persistence").exists():
        pytest.skip("baselines not run")
    m = metric_table(read_predictions("Persistence"))
    btc = m[m["Coin"] == "BTC"].iloc[0]
    print(f"\nPersistence BTC: R2={btc.R2:.3f} MAPE={btc.MAPE:.1f}%")
    assert btc.R2 < 0.6 and btc.MAPE > 20, "persistence too good -> target overlaps the input (alignment error)"


# ---------------------------------------------------------------- 3. no future leakage
def test_inputs_and_features_ignore_future(panel):
    ret, rv, origins, _ = panel
    R = rv.to_numpy()
    for p in origins["pos"].sample(20, random_state=4):
        assert input_rows(p).max() == p and graph_rows(p).max() + 143 == p
        R2 = R.copy()
        R2[p + 1:] = RNG.uniform(0, 1, R2[p + 1:].shape)
        np.testing.assert_array_equal(har_features(R, np.array([p])), har_features(R2, np.array([p])))
        np.testing.assert_array_equal(R[input_rows(p)], R2[input_rows(p)])


def test_garch_forecast_ignores_future(panel):
    ret, rv, origins, folds = panel
    f = folds[10]
    _, te = fold_origins(origins, f)
    ot = pd.DatetimeIndex(te["Origin_Time"])
    cal = rv.index[(rv.index.hour == 0) & (rv.index.minute == 0) & (rv.index > rv.dropna().index[0])
                   & (rv.index <= f.test_start - DAY)]
    cal_y = rv.loc[cal + DAY, ["BTC"]].to_numpy()
    cut = ot[12]
    sub = ret[["BTC"]]
    noisy = sub.copy()
    after = noisy.index > cut
    noisy.loc[after, "BTC"] = RNG.normal(0, 0.05, after.sum())
    a, _ = garch(sub, STUDY_START, f.test_start, cal, cal_y, ot)
    b, _ = garch(noisy, STUDY_START, f.test_start, cal, cal_y, ot)
    np.testing.assert_allclose(a[ot <= cut], b[ot <= cut], rtol=1e-10)
    assert not np.allclose(a[ot > cut], b[ot > cut])


# ---------------------------------------------------------------- 4. purge
def test_purge_and_fold_layout(panel):
    _, rv, origins, folds = panel
    seen = set()
    for f in folds:
        tr, te = fold_origins(origins, f)
        assert tr["Target_End"].max() <= te["Target_Start"].min()
        assert tr["Origin_Time"].max() + DAY == f.test_start
        assert te["is_midnight"].all() and len(te) == (37 if f.fold == len(folds) else 30)
        assert len(tr) == 29 * 144 + 1
        days = set(te["Origin_Time"])
        assert not (days & seen)
        seen |= days
    # paper Sec. 4.1: 25 folds, last test block 37 days, 757 evaluation days ending 2025-06-30
    assert len(folds) == 25
    assert folds[0].test_start == pd.Timestamp("2023-06-05", tz="UTC")
    assert max(seen) == pd.Timestamp("2025-06-30", tz="UTC")
    assert len(seen) == 757 == (max(seen) - min(seen)).days + 1  # every evaluation day covered once


# ---------------------------------------------------------------- 6. identical targets across models
def test_all_models_share_targets(reference):
    models = [d.name for d in RESULTS_DIR.iterdir()
              if d.is_dir() and not d.name.startswith("_") and any(d.glob("seed*.csv"))] if RESULTS_DIR.exists() else []
    if not models:
        pytest.skip("no results")
    key = ["Fold", "Origin_Time", "Target_Start", "Target_End", "Coin", "Actual_RV"]
    for m in models:
        d = read_predictions(m)
        ref = reference[reference["Fold"].isin(d["Fold"].unique())] if m.endswith("@daily") else reference
        ref = ref[key].sort_values(["Fold", "Origin_Time", "Coin"]).reset_index(drop=True)
        for seed, g in d.groupby("Seed"):
            g = g[key].sort_values(["Fold", "Origin_Time", "Coin"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(g, ref, check_dtype=False, check_exact=False, rtol=1e-9)


def test_daily_setting_folds(panel):
    """Sec. 4.2 / 5.6: 14 folds, 427 common evaluation days; 180-day train window, purge, 30 daily inputs with
    a 144-day graph each, all before the first test origin."""
    ret, rv, origins, folds30 = panel
    r_day, rv_day = daily_panel(ret, rv)
    folds = daily_folds(origins, rv_day.index)
    assert [f.fold for f in folds] == list(range(12, 26))
    assert sum(len(fold_origins(origins, f)[1]) for f in folds) == 427
    by = {f.fold: f for f in folds30}
    for f in folds:
        assert (f.test_start, f.test_end) == (by[f.fold].test_start, by[f.fold].test_end)
        tr, te = fold_origins(origins, f, stride=144)
        assert tr["is_midnight"].all() and len(tr) == 180
        assert tr["Target_End"].max() <= te["Target_Start"].min()
        first = np.searchsorted(rv_day.index, tr["Origin_Time"].min())
        assert first - 29 - 143 >= 0                      # first input day has a full 144-day graph window
    # daily features are aggregates of the 10-min panel
    d = rv_day.index[200]
    np.testing.assert_allclose(r_day.loc[d], ret.loc[(ret.index > d - DAY) & (ret.index <= d)].sum(), rtol=1e-10)
    np.testing.assert_allclose(rv_day.loc[d], (ret.loc[(ret.index > d - DAY) & (ret.index <= d)] ** 2).sum(), rtol=1e-10)
