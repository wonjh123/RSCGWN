"""Rolling-fold training of the deep-learning models on the shared sample index (paper Sec. 3-4).

Usage (one seed per call; the paper reports 20 seeds, e.g. --seed 1 ... 20):
    python -m src.train.train_dl --model lstm --seed 1
    python -m src.train.train_dl --model gwn --graph ete --seed 1           # static graph  (GWN_g)
    python -m src.train.train_dl --model dyngwn --graph te --seed 1         # dynamic graph (DynGWN_g)
    python -m src.train.train_dl --model rscgwn --seed 1                    # proposed model (6 graphs)
    python -m src.train.train_dl --model rscgwn --graphs rse --seed 1       # Table 4: RSE-only
    python -m src.train.train_dl --model rscgwn --graphs causal --seed 1    # Table 4: Causal-only
    python -m src.train.train_dl --model rscgwn --weighting equal --seed 1  # Table 5: Adjacency / Equal
    python -m src.train.train_dl --model rscgwn --fusion representation [--weighting equal] --seed 1  # Table 5
    add --freq daily for the daily-data setting (Sec. 5.6, Table 9)
Writes results/<Name>/seed<k>.csv (+ .log, config.json; gate weights for learned gates: gate_seed<k>.csv).

Per fold (all statistics from the purged train origins only):
  inputs  x_i,t = [r_i,t, RV_i,t] (eq. 1) over the last T steps (10-min: T = 144 bars; daily: 30 days),
          z-scored per (coin, feature) with train statistics
  graphs  A_k,t for every input step t (eq. 4); GWN_g: the graph at the first train origin for every t (eq. 18)
  gate    z_t = [RV_BTC,t, TailScore_t], TailScore_t = (RV_BTC,t - Q90) / Q90, Q90 = 90th percentile of the BTC
          rolling RV over the fold's train period (eq. 10)
  target  log(RV_{o+144} + 1e-6), standardised per coin; inverse: exp(z*std + mean) - 1e-6 (Sec. 4.2)
  train   10-min: every 10-min origin of the 30-day train window; daily: every day of the 180-day window;
          shuffled; L1 loss, Adam(1e-3, wd 1e-4), grad-norm clip 5, batch 32, 50 epochs, no early stopping
  test    00:00 UTC origins of the fold
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

torch.backends.cudnn.benchmark = True

from src.config import COINS, TARGET_COIN
from src.data.samples import (DAILY_T_IN, GRAPH_WINDOW, H, T_IN, daily_folds, daily_panel,
                              fold_origins, load_panel, make_folds, origin_table, reference_target_table, targets)
from src.eval.io import EPS, RESULTS_DIR, inverse_log_target, write_predictions
from src.eval.metrics import metric_table
from src.graphs.build_graphs import load_graph
from src.models.gwn import GraphWaveNet, receptive_field
from src.models.lstm import PerCoinLSTM

TRAIN = {"epochs": 50, "batch": 32, "lr": 1e-3, "weight_decay": 1e-4, "clip": 5.0}
# paper Sec. 4.2: 2 blocks x 4 layers, kernel 2, dilations 1, 2, 4, 8 -> receptive field 31 steps
BACKBONE = {"blocks": 2, "layers": 4, "kernel_size": 2, "dropout": 0.3, "gate_hidden": 32}
LSTM = {"hidden": 16, "layers": 2}
GROUPS = {"all": ["pe", "ae", "gnole", "granger", "te", "ete"], "rse": ["pe", "ae", "gnole"],
          "causal": ["granger", "te", "ete"]}


class Windows:
    """GPU-resident features / graphs / gate inputs; returns model inputs for a vector of origin rows.
    Rows index the panel of the setting (10-min bars or days); graph g ends at row g + GRAPH_WINDOW - 1."""

    def __init__(self, feat: np.ndarray, graphs: np.ndarray | None, rv_btc: np.ndarray, t_in: int, device):
        self.feat = torch.tensor(feat, dtype=torch.float32, device=device)            # (R, N, F)
        self.graphs = None if graphs is None else torch.tensor(graphs, dtype=torch.float32, device=device)  # (G, K, N, N)
        self.rv_btc = torch.tensor(rv_btc, dtype=torch.float32, device=device)        # (R,)
        self.offsets = torch.arange(-(t_in - 1), 1, device=device)
        self.mean = self.std = None
        self.q90 = None
        self.fixed_graph_row = None   # GWN_g: row whose graph is used for every step

    def set_stats(self, mean, std, q90):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.feat.device)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.feat.device)
        self.q90 = float(q90)

    def gate_input(self, rows: torch.Tensor) -> torch.Tensor:
        rv = self.rv_btc[rows]
        return torch.stack([rv, (rv - self.q90) / self.q90], dim=-1)                 # eq. (10)

    def __call__(self, pos: torch.Tensor):
        idx = pos[:, None] + self.offsets                                               # (B, T) rows <= pos
        x = ((self.feat[idx] - self.mean) / self.std).permute(0, 3, 2, 1).contiguous()  # (B, F, N, T)
        g = None
        if self.graphs is not None:
            gi = idx - (GRAPH_WINDOW - 1)
            if self.fixed_graph_row is not None:
                gi = torch.full_like(gi, self.fixed_graph_row - (GRAPH_WINDOW - 1))
            g = self.graphs[gi]                                                         # (B, T, K, N, N)
        return x, g, self.gate_input(idx)


def model_name(a) -> str:
    if a.model == "lstm":
        n = "LSTM"
    elif a.model in ("gwn", "dyngwn"):
        n = f"{'GWN' if a.model == 'gwn' else 'DynGWN'}-{a.graph}"
    else:
        n = "RSCGWN"
        if a.graphs != "all":
            n += "-RSE" if a.graphs == "rse" else "-Causal"
        if a.fusion == "representation":
            n += "-Rep" + ("Equal" if a.weighting == "equal" else "Learned")
        elif a.weighting == "equal":
            n += "-AdjEqual"
    return n + ("@daily" if a.freq == "daily" else "")


def make_model(a, n_nodes, n_feat, t_in, device):
    if a.model == "lstm":
        return PerCoinLSTM(n_nodes, n_feat, LSTM["hidden"], LSTM["layers"]).to(device)
    K = len(GROUPS[a.graphs]) if a.model == "rscgwn" else 1
    fusion = a.fusion if a.model == "rscgwn" else "single"
    return GraphWaveNet(n_nodes, n_feat, t_in, K, fusion, a.weighting, BACKBONE["blocks"], BACKBONE["layers"],
                        BACKBONE["kernel_size"], dropout=BACKBONE["dropout"],
                        gate_hidden=BACKBONE["gate_hidden"]).to(device)


def predict(model, win, pos, device, batch=256):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(pos), batch):
            x, g, z = win(torch.as_tensor(pos[s:s + batch], device=device))
            out.append(model(x, g, z)[:, 0, :, 0].cpu().numpy())
    return np.concatenate(out)


def setting_data(a):
    """-> rows index, features (R, N, 2), BTC RV (R,), graph names, folds, row-of-origin mapping, t_in, stride."""
    ret, rv = load_panel()
    origins = origin_table(rv.index, rv)
    if a.freq == "10min":
        index, r, v = rv.index, ret.to_numpy(), rv.to_numpy()
        folds, t_in, stride = make_folds(origins), T_IN, 1
    else:
        r_day, rv_day = daily_panel(ret, rv)
        index, r, v = rv_day.index, r_day.to_numpy(), rv_day.to_numpy()
        folds, t_in, stride = daily_folds(origins, index), DAILY_T_IN, H                # one origin per day
    feat = np.stack([r, v], axis=-1)                                                     # eq. (1): [r, RV]
    return origins, rv, index, feat, v[:, COINS.index(TARGET_COIN)], folds, t_in, stride


def load_graphs(names, index, freq):
    arrs = []
    for n in names:
        gt, coins, A = load_graph(n, freq=freq)
        assert coins == COINS and gt.equals(index[GRAPH_WINDOW - 1:].as_unit("ns")), f"{n}: graph times != panel"
        arrs.append(A)
    return np.stack(arrs, axis=1)                                                        # (G, K, N, N)


def run(a, log=print):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    origins, rv, index, feat, rv_btc, folds, t_in, stride = setting_data(a)
    names = GROUPS[a.graphs] if a.model == "rscgwn" else ([a.graph] if a.model in ("gwn", "dyngwn") else [])
    G = load_graphs(names, index, a.freq) if names else None
    win = Windows(feat, G, rv_btc, t_in, device)
    N, F = feat.shape[1], feat.shape[2]
    rows, gates = [], []
    for f in folds:
        if a.folds and f.fold not in a.folds:
            continue
        t0 = time.time()
        torch.manual_seed(a.seed * 1000 + f.fold)
        np.random.seed(a.seed * 1000 + f.fold)
        tr, te = fold_origins(origins, f, stride)
        tr_pos = np.searchsorted(index, tr["Origin_Time"].to_numpy())                    # rows of the setting
        te_pos = np.searchsorted(index, te["Origin_Time"].to_numpy())
        assert (index[tr_pos] == tr["Origin_Time"].to_numpy()).all() and (index[te_pos] == te["Origin_Time"].to_numpy()).all()
        assert tr_pos.min() - (t_in - 1) >= (GRAPH_WINDOW - 1 if G is not None else 0)
        span = np.arange(tr_pos.min() - (t_in - 1), tr_pos.max() + 1)                     # all train input rows
        win.set_stats(feat[span].mean(0), feat[span].std(0), np.quantile(rv_btc[span], 0.9))
        win.fixed_graph_row = int(tr_pos.min()) if a.model == "gwn" else None           # first train origin
        ytr = np.log(targets(tr, rv) + EPS)
        y_mean, y_std = ytr.mean(0), ytr.std(0)
        Y = torch.tensor((ytr - y_mean) / y_std, dtype=torch.float32, device=device)
        model = make_model(a, N, F, t_in, device)
        opt = torch.optim.Adam(model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
        P = torch.as_tensor(tr_pos, device=device)
        epochs = a.epochs or TRAIN["epochs"]
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(P), device=device)
            tot = 0.0
            for s in range(0, len(P), TRAIN["batch"]):
                b = perm[s:s + TRAIN["batch"]]
                if len(b) < 2 and a.model != "lstm":                                     # BatchNorm needs > 1
                    continue
                x, g, z = win(P[b])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
                    out = model(x, g, z)[:, 0, :, 0]
                loss = torch.nn.functional.l1_loss(out.float(), Y[b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip"])
                opt.step()
                tot += loss.item() * len(b)
            if ep in (0, epochs - 1):
                log(f"  fold {f.fold} epoch {ep + 1} train L1 {tot / len(P):.4f}")
        pred = inverse_log_target(predict(model, win, te_pos, device), y_mean, y_std)
        y = targets(te, rv)
        for ci, c in enumerate(COINS):
            rows.append(pd.DataFrame({"Fold": f.fold, "Origin_Time": te["Origin_Time"].to_numpy(), "Coin": c,
                                      "Actual_RV": y[:, ci], "Predicted_RV": pred[:, ci]}))
        if getattr(model, "gate", None) is not None:                                     # Figure 3
            t = index
            sel = np.flatnonzero((t > f.test_start - pd.Timedelta("1D")) & (t <= f.test_end + pd.Timedelta("1D")))
            with torch.no_grad():
                model.eval()
                zz = win.gate_input(torch.as_tensor(sel, device=device))
                w = model.gate(zz).cpu().numpy()
            gates.append(pd.DataFrame({"Fold": f.fold, "time": t[sel], "RV_BTC": zz[:, 0].cpu().numpy(),
                                       "TailScore": zz[:, 1].cpu().numpy(),
                                       **{n: w[:, k] for k, n in enumerate(names)}}))
        log(f"fold {f.fold:2d} done in {time.time() - t0:.0f}s  test BTC MAE {np.abs(pred[:, 0] - y[:, 0]).mean():.2e}")
    return pd.concat(rows, ignore_index=True), (pd.concat(gates, ignore_index=True) if gates else None), folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "gwn", "dyngwn", "rscgwn"], required=True)
    ap.add_argument("--graph", choices=GROUPS["all"], default=None, help="gwn / dyngwn: the single graph")
    ap.add_argument("--graphs", choices=list(GROUPS), default="all", help="rscgwn: graph group (Table 4)")
    ap.add_argument("--fusion", choices=["adjacency", "representation"], default="adjacency", help="rscgwn (Table 5)")
    ap.add_argument("--weighting", choices=["learned", "equal"], default="learned", help="rscgwn (Table 5)")
    ap.add_argument("--freq", choices=["10min", "daily"], default="10min")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="subset of folds (debug; not written)")
    ap.add_argument("--epochs", type=int, default=None, help="override the 50 epochs (debug; not written)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for training steps (prediction stays fp32)")
    ap.add_argument("--skip-existing", action="store_true", help="exit if results/<Name>/seed<k>.csv exists (resume)")
    a = ap.parse_args()
    if a.model in ("gwn", "dyngwn") and a.graph is None:
        ap.error("--graph is required for gwn / dyngwn")
    debug = bool(a.folds) or a.epochs is not None
    name = model_name(a)
    out_dir = RESULTS_DIR / name
    if a.skip_existing and not debug and (out_dir / f"seed{a.seed}.csv").exists():
        print(f"{name} seed {a.seed}: exists, skipped", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / f"{'debug_' if debug else ''}seed{a.seed}.log", "w", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t_in = T_IN if a.freq == "10min" else DAILY_T_IN
    cfg = {"train": TRAIN, "freq": a.freq, "T": t_in, "H": H, "amp_bf16_train": a.amp,
           "model": LSTM if a.model == "lstm" else
           {**BACKBONE, "receptive_field": receptive_field(BACKBONE["blocks"], BACKBONE["layers"],
                                                           BACKBONE["kernel_size"]),
            "graphs": GROUPS[a.graphs] if a.model == "rscgwn" else [a.graph],
            "graph_mode": "static (first train origin)" if a.model == "gwn" else "dynamic",
            "fusion": a.fusion if a.model == "rscgwn" else "single",
            "weighting": a.weighting if a.model == "rscgwn" else None},
           "inputs": "[r, RV] z-scored per coin/feature on train inputs"}
    if not debug:
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"{name} seed {a.seed} cfg {json.dumps(cfg)}")
    df, gates, folds = run(a, log)
    tab = metric_table(df.assign(Model=name))
    if debug:
        log("\n" + tab[tab["Coin"] == TARGET_COIN].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        return
    write_predictions(df, name, a.seed, reference_target_table([f.fold for f in folds]))
    if gates is not None:
        gates.to_csv(out_dir / f"gate_seed{a.seed}.csv", index=False, float_format="%.6g")
    log("\n" + tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
