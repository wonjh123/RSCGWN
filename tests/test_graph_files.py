"""Sanity check #5: saved graph tensors are aligned to the feature index by explicit timestamps,
and spot-checked values equal a fresh recomputation from the window ending at that timestamp."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import BARS_PER_DAY, COINS, PROCESSED_DIR
from src.graphs.build_graphs import GRAPH_DIR, load_graph
from src.graphs.measures import granger_graph, rse_graphs, te_ete_graphs

NAMES = ["pe", "ae", "gnole", "granger", "te", "ete"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pytestmark = pytest.mark.skipif(not all((GRAPH_DIR / f"{n}.npz").exists() for n in NAMES),
                                reason="graphs not built yet")


@pytest.fixture(scope="module")
def ret():
    return pd.read_parquet(PROCESSED_DIR / "ret_10min.parquet")


@pytest.mark.parametrize("name", NAMES)
def test_timestamps_and_shape(name, ret):
    times, coins, A = load_graph(name)
    assert coins == COINS
    expected = ret.index[BARS_PER_DAY - 1:]          # first graph: window (05-04 00:00, 05-05 00:00]
    assert times.equals(pd.DatetimeIndex(expected).as_unit("ns"))
    assert times[0] == pd.Timestamp("2023-05-05 00:00", tz="UTC")
    assert A.shape == (len(expected), 10, 10)
    assert np.isfinite(A).all()
    assert (A[:, range(10), range(10)] == 0).all()
    assert A.min() >= 0 and A.max() <= 1


@pytest.mark.parametrize("name", NAMES)
def test_params_recorded(name):
    p = json.loads(str(np.load(GRAPH_DIR / f"{name}.npz")["params"]))
    assert p["window"] == BARS_PER_DAY


def test_spot_values_match_recompute(ret):
    """Pick timestamps, slice the 144 returns ending AT that timestamp, recompute, compare to file."""
    r = ret.to_numpy()
    rng = np.random.default_rng(7)
    graphs = {n: load_graph(n, normalized=False) for n in ["pe", "ae", "gnole", "granger", "te"]}
    times = graphs["pe"][0]
    for gi in rng.choice(len(times), 5, replace=False):
        t = times[gi]
        end = ret.index.get_loc(t)
        w = torch.tensor(r[end - BARS_PER_DAY + 1: end + 1].T[None], device=DEV)
        re = rse_graphs(w)
        for n in ["pe", "ae", "gnole"]:
            np.testing.assert_allclose(graphs[n][2][gi], re[n][0].cpu().numpy(), atol=1e-6)
        np.testing.assert_array_equal(graphs["granger"][2][gi], granger_graph(w)[0].cpu().numpy())
        te = te_ete_graphs(w, n_surrogate=2)["te"][0].cpu().numpy()
        np.testing.assert_allclose(graphs["te"][2][gi], te, atol=1e-6)


def test_ete_structure():
    _, _, raw = load_graph("ete", normalized=False)
    _, _, te = load_graph("te", normalized=False)
    off = ~np.eye(10, dtype=bool)
    fallback = np.all(np.isclose(raw[:, off], 1e-3), axis=1)
    assert (raw[~fallback] <= te[~fallback] + 1e-6).all()
    print(f"ETE fallback windows: {fallback.mean():.3%}; mean edge density {(raw[~fallback][:, off] > 0).mean():.3f}")


@pytest.mark.parametrize("name", NAMES)
def test_daily_graphs(name):
    """Daily setting: graph at day t from the 144 daily returns ending at t (00:00 UTC)."""
    from src.data.samples import daily_panel, load_panel
    r_day, _ = daily_panel(*load_panel())
    times, coins, A = load_graph(name, freq="daily")
    assert coins == COINS and times.equals(pd.DatetimeIndex(r_day.index[BARS_PER_DAY - 1:]).as_unit("ns"))
    assert np.isfinite(A).all() and A.min() >= 0 and A.max() <= 1
    if name == "pe":
        gi = 100
        w = torch.tensor(r_day.to_numpy()[gi: gi + BARS_PER_DAY].T[None], device=DEV)
        _, _, raw = load_graph("pe", normalized=False, freq="daily")
        np.testing.assert_allclose(raw[gi], rse_graphs(w)["pe"][0].cpu().numpy(), atol=1e-6)
