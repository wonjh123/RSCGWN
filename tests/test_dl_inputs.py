"""Sanity check #3 for DL: input tensors, gate inputs and predictions for origin o are unchanged when every
feature/graph row after o is replaced by noise. Also checks the window layout (10-min and daily) and GWN_g's
fixed graph."""
import numpy as np
import pytest
import torch

from src.data.samples import DAILY_T_IN, GRAPH_WINDOW, T_IN, input_rows, load_panel, origin_table
from src.models.gwn import GraphWaveNet
from src.models.lstm import PerCoinLSTM
from src.train.train_dl import Windows

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 6


@pytest.fixture(scope="module")
def setup():
    ret, rv = load_panel()
    feat = np.stack([ret.to_numpy(), rv.to_numpy()], -1)[:6000]
    rng = np.random.default_rng(0)
    graph = rng.uniform(0, 1, (len(feat) - GRAPH_WINDOW + 1, K, 10, 10)).astype(np.float32)
    origins = origin_table(rv.index[:6000], rv.iloc[:6000])
    return feat, graph, rv.to_numpy()[:6000, 0], origins["pos"].to_numpy()


def make_win(feat, graph, rv_btc, t_in=T_IN):
    w = Windows(feat, graph, rv_btc, t_in, DEV)
    w.set_stats(np.zeros((10, 2)), np.ones((10, 2)), 1e-3)
    return w


def test_window_layout(setup):
    feat, graph, rv_btc, pos = setup
    w = make_win(feat, graph, rv_btc)
    p = int(pos[100])
    x, g, z = w(torch.tensor([p], device=DEV))
    assert x.shape == (1, 2, 10, T_IN) and g.shape == (1, T_IN, K, 10, 10) and z.shape == (1, T_IN, 2)
    np.testing.assert_allclose(x[0].permute(2, 1, 0).cpu().numpy(), feat[input_rows(p)], rtol=1e-6)
    # graph of the last input step = graph whose window ends at row p
    np.testing.assert_array_equal(g[0, -1].cpu().numpy(), graph[p - (GRAPH_WINDOW - 1)])
    # gate input eq. (10): [RV_BTC,t, (RV_BTC,t - Q90) / Q90]
    np.testing.assert_allclose(z[0, -1].cpu().numpy(), [rv_btc[p], (rv_btc[p] - 1e-3) / 1e-3], rtol=1e-5)
    # GWN_g: every step uses the graph at the fixed row
    w.fixed_graph_row = int(pos[0])
    _, g2, _ = w(torch.tensor([p], device=DEV))
    assert (g2[0] == g2[0, :1]).all()
    np.testing.assert_array_equal(g2[0, 0].cpu().numpy(), graph[int(pos[0]) - (GRAPH_WINDOW - 1)])


def test_daily_window_layout(setup):
    feat, graph, rv_btc, _ = setup
    w = make_win(feat, graph, rv_btc, DAILY_T_IN)
    p = 400
    x, g, _ = w(torch.tensor([p], device=DEV))
    assert x.shape == (1, 2, 10, DAILY_T_IN) and g.shape == (1, DAILY_T_IN, K, 10, 10)
    np.testing.assert_allclose(x[0].permute(2, 1, 0).cpu().numpy(), feat[p - DAILY_T_IN + 1: p + 1], rtol=1e-6)


MODELS = {
    "lstm": lambda: PerCoinLSTM(10),
    "dyngwn": lambda: GraphWaveNet(10, 2, T_IN, 1, "single"),
    "rscgwn": lambda: GraphWaveNet(10, 2, T_IN, K, "adjacency", "learned"),
    "rep-learned": lambda: GraphWaveNet(10, 2, T_IN, K, "representation", "learned"),
}


@pytest.mark.parametrize("kind", list(MODELS))
def test_future_perturbation(setup, kind):
    feat, graph, rv_btc, pos = setup
    rng = np.random.default_rng(1)
    torch.manual_seed(0)
    model = MODELS[kind]().to(DEV).eval()
    for o in pos[rng.choice(len(pos), 6, replace=False)]:
        f2, g2, r2 = feat.copy(), graph.copy(), rv_btc.copy()
        f2[o + 1:] = rng.normal(size=f2[o + 1:].shape)
        g2[o - (GRAPH_WINDOW - 1) + 1:] = rng.uniform(size=g2[o - (GRAPH_WINDOW - 1) + 1:].shape)
        r2[o + 1:] = rng.uniform(size=r2[o + 1:].shape)
        outs = []
        for f_, g_, r_ in [(feat, graph, rv_btc), (f2, g2, r2)]:
            x, g, z = make_win(f_, g_[:, :1] if kind == "dyngwn" else g_, r_)(torch.tensor([o], device=DEV))
            with torch.no_grad():
                outs.append((x, g, z, model(x, g, z)))
        for a, b in zip(*outs):
            assert torch.equal(a, b)


def test_backbone_matches_paper():
    """Sec. 4.2: 2 blocks x 4 layers, kernel 2 -> receptive field 31; 144 inputs leave 114 positions."""
    m = GraphWaveNet(10, 2, T_IN, K, "adjacency")
    assert m.rf == 31 and m.end_conv_1.kernel_size == (1, 114)
    assert [c.dilation[1] for c in m.filter_convs] == [1, 2, 4, 8, 1, 2, 4, 8]
    gate = m.gate.net
    assert gate[0].in_features == 2 and gate[0].out_features == 32 and gate[2].out_features == K


def test_adjacency_fusion_equals_mixed_single_graph():
    """Adjacency-level fusion with weights w is the single-graph model fed A_mix = Σ w_k A_k (eq. 11)."""
    torch.manual_seed(0)
    T = 40
    fused = GraphWaveNet(5, 2, T, 3, "adjacency", "equal").eval()
    single = GraphWaveNet(5, 2, T, 1, "single").eval()
    single.load_state_dict(fused.state_dict())
    x, A = torch.randn(2, 2, 5, T), torch.rand(2, T, 3, 5, 5)
    with torch.no_grad():
        a = fused(x, A)
        b = single(x, A.mean(2, keepdim=True))
    torch.testing.assert_close(a, b)
