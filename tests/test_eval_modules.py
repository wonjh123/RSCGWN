"""Evaluation module checks: metric definitions (paper eq. 19-20), co-jump detection (eq. 21-22),
DM / Wilcoxon / Holm (Table 6), regime and high-volatility subsets, HAR features, GARCH horizon sum."""
import numpy as np
import pandas as pd
import pytest

from src.eval.cojump import MU1, daily_intensity, jump_flags
from src.eval.metrics import metrics, qlike
from src.eval.stats_tests import dm_hln, holm, newey_west_lrv
from src.eval.subsets import bull_bear, cojump_metrics, high_vol_mask
from src.models.baselines import _horizon_coefficients, har_features


def test_metric_definitions():
    y, yh = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 2.0])
    m = metrics(y, yh)
    assert m["MAE"] == pytest.approx(1.0) and m["MSE"] == pytest.approx(5 / 3)
    assert m["MAPE"] == pytest.approx(100 * (1 + 0 + 0.5) / 3)
    assert m["MPE"] == pytest.approx(100 * (-1 + 0 + 0.5) / 3)      # (y - ŷ)/y: + = under-prediction
    assert metrics([2.0], [1.0])["MPE"] > 0
    assert m["R2"] == pytest.approx(1 - 5 / np.sum((y - y.mean()) ** 2))
    assert qlike(2.0, 1.0) > qlike(1.0, 2.0) > 0 and qlike(1.0, 1.0) == 0   # under-prediction penalised more


def test_jump_flags_bipower():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1e-3, 500)
    r[300] = 0.02                                                        # 20 sd jump
    close = pd.Series(100 * np.exp(np.concatenate([[0], np.cumsum(r)])),
                      index=pd.date_range("2024-01-01", periods=501, freq="1min", tz="UTC"))
    f = jump_flags(close)
    assert f.iloc[301] and f.iloc[:61].sum() == 0                        # needs w = 60 previous products
    s = close.index[400]
    a = np.log(close).diff().abs()
    sig2 = (a * a.shift(1)).loc[:s].iloc[-61:-1].mean() / MU1 ** 2       # u = s-60 .. s-1
    assert f.loc[s] == (a.loc[s] > 4 * np.sqrt(sig2))


def test_cojump_intensity_and_metrics():
    I = daily_intensity()
    assert (I["I"] >= 0).all() and (I["I"] <= 144).all() and len(I) == 789
    days = pd.DatetimeIndex(I.index[40:140])
    y = np.ones(100)
    yh = np.where(I["I"].iloc[40:140].to_numpy() >= np.quantile(I["I"].iloc[40:140], 0.8), 0.5, 1.0)
    m = cojump_metrics(days, y, yh)
    assert m["Co-jump QLIKE"] == pytest.approx(qlike(1.0, 0.5)) and m["Overall QLIKE"] < m["Co-jump QLIKE"]
    w = I["I"].iloc[40:140].to_numpy()
    assert m["Co-jump Weighted Loss"] == pytest.approx((w * qlike(y, yh)).sum() / w.sum())


def test_dm_hln_and_holm():
    rng = np.random.default_rng(0)
    a = rng.exponential(1, 757)
    b = a + rng.normal(0.05, 0.3, 757)
    stat, p = dm_hln(a, b)
    d = a - b
    lag = int(np.floor(757 ** (1 / 3)))
    assert lag == 9
    expect = d.mean() / np.sqrt(newey_west_lrv(d, lag) / 757) * np.sqrt((757 - 1) / 757)
    assert stat == pytest.approx(expect) and stat < 0 and p < 0.01
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_subsets():
    y = np.arange(1, 101, dtype=float)
    assert high_vol_mask(y, 0.90).sum() == 10 and high_vol_mask(y, 0.99).sum() == 1
    r = bull_bear(pd.date_range("2024-01-01", "2024-03-01"))
    assert set(r) <= {"bull", "bear"}


def test_har_features_use_past_only():
    rv = np.arange(1, 1001, dtype=float)[:, None]
    f = har_features(rv, np.array([999]), step=10)
    assert f[0, 0, 0] == 1000 and f[0, 0, 1] == np.mean(1000 - 10 * np.arange(7))
    f0 = har_features(rv, np.array([25]), step=10)                      # only 3 days available
    assert f0[0, 0, 2] == np.mean([26, 16, 6])


def test_garch_horizon_sum():
    om, al, be, s2 = 0.1, 0.1, 0.8, 2.0
    A, B = _horizon_coefficients(al + be, 144)
    direct, v = 0.0, s2
    for _ in range(144):
        direct += v
        v = om + (al + be) * v
    assert om * A + B * s2 == pytest.approx(direct)
