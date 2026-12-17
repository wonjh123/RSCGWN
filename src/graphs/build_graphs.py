"""Compute the six rolling graphs (paper Sec. 3.2-3.3, Appendix A) with timestamps.

10-min setting: window = the 144 ten-minute returns ending at bar t (t = bar END time, UTC), one graph per bar.
Daily setting (paper Sec. 4.2): window = the 144 daily returns ending at day t (00:00 UTC), one graph per day.

Usage:
    python -m src.graphs.build_graphs                                 # 10-min, all groups, resumable
    python -m src.graphs.build_graphs --freq daily                    # daily graphs -> data/graphs/daily/
    python -m src.graphs.build_graphs --groups te --limit 2048        # timing on a prefix
Outputs data/graphs[/daily]/{pe,ae,gnole,granger,te,ete}.npz with
    time (int64 ns since epoch, UTC), coins, raw (G,N,N) float32, norm (G,N,N) float32, params (json)
Chunks are cached under data/graphs/_chunks/<group>/ so an interrupted run resumes.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import BARS_PER_DAY, COINS, PROCESSED_DIR, ROOT
from src.graphs.measures import granger_graph, normalize_offdiag, rse_graphs, te_ete_graphs

GRAPH_DIR = ROOT / "data" / "graphs"
PARAMS = {
    "window": BARS_PER_DAY,
    "rse": {"m": 3, "tau": 1, "series": "d_ij = r_i - r_j", "ties": "stable (time order)"},
    "granger": {"max_lag": 12, "alpha": 0.05, "rule": "min_k p_k < alpha (SSR F-test)"},
    "te": {"n_bins": 3, "binning": "equal width, shared by all coins of the window (eq. A.15)", "k": 1, "l": 1,
           "n_surrogate": 20, "ete_rule": "TE - mean(TE_s) > std(TE_s)/sqrt(M_s) (eq. A.18), source shuffled",
           "ete_fallback": 1e-3, "seed": 20230504},
    "direction": "A[i,j]: source i -> target j (causal); RSE symmetric",
    "normalization": "per-matrix min-max over off-diagonal, diagonal 0",
}
GROUP_OUTPUTS = {"rse": ["pe", "ae", "gnole"], "granger": ["granger"], "te": ["te", "ete"]}
CHUNK = {"rse": 2048, "granger": 512, "te": 1024}


def graph_dir(freq: str = "10min") -> Path:
    return GRAPH_DIR if freq == "10min" else GRAPH_DIR / "daily"


def load_returns(freq: str = "10min") -> pd.DataFrame:
    ret = pd.read_parquet(PROCESSED_DIR / "ret_10min.parquet")
    assert list(ret.columns) == COINS and not ret.isna().any().any()
    if freq == "daily":
        from src.data.samples import daily_panel
        rv = pd.read_parquet(PROCESSED_DIR / "rv_10min.parquet")
        ret, _ = daily_panel(ret, rv)
        assert not ret.isna().any().any()
    return ret


def compute_chunk(group: str, w: torch.Tensor, chunk_id: int) -> dict:
    if group == "rse":
        p = PARAMS["rse"]
        return rse_graphs(w, p["m"], p["tau"])
    if group == "granger":
        p = PARAMS["granger"]
        return {"granger": granger_graph(w, p["max_lag"], p["alpha"])}
    p = PARAMS["te"]
    gen = torch.Generator(device=w.device).manual_seed(p["seed"] + chunk_id)
    out = te_ete_graphs(w, p["n_bins"], p["n_surrogate"], p["ete_fallback"], generator=gen)
    return {"te": out["te"], "ete": out["ete"]}


def run_group(group: str, ret: pd.DataFrame, device, limit=None, log=print, out_dir: Path = GRAPH_DIR):
    W = PARAMS["window"]
    r = torch.tensor(ret.to_numpy().T, dtype=torch.float64, device=device)  # (N, T)
    n_graphs = r.shape[1] - W + 1
    if limit:
        n_graphs = min(n_graphs, limit)
    times = ret.index[W - 1: W - 1 + n_graphs]
    cdir = out_dir / "_chunks" / group
    cdir.mkdir(parents=True, exist_ok=True)
    size = CHUNK[group]
    starts = list(range(0, n_graphs, size))
    t0 = time.time()
    done_new = 0
    for ci, s in enumerate(starts):
        e = min(s + size, n_graphs)
        f = cdir / f"{s:07d}_{e:07d}.npz"
        if f.exists():
            continue
        w = r.unfold(1, W, 1)[:, s:e, :].permute(1, 0, 2).contiguous()  # (G, N, W): window g ends at s+g+W-1
        with torch.no_grad():
            out = compute_chunk(group, w, ci)
        np.savez(f, **{k: v.float().cpu().numpy() for k, v in out.items()},
                 time=times[s:e].as_unit("ns").asi8)
        done_new += e - s
        el = time.time() - t0
        remaining = sum(min(x + size, n_graphs) - x for x in starts[ci + 1:]
                        if not (cdir / f"{x:07d}_{min(x + size, n_graphs):07d}.npz").exists())
        log(f"[{group}] {e}/{n_graphs}  elapsed {el / 60:.1f}m  ETA {el / done_new * remaining / 60:.1f}m")
    return assemble(group, times, cdir, starts, size, n_graphs, write=not limit, out_dir=out_dir)


def load_graph(name: str, normalized: bool = True, freq: str = "10min"):
    """-> (DatetimeIndex UTC of window END bars, coins list, (G, N, N) float32 array)."""
    z = np.load(graph_dir(freq) / f"{name}.npz")
    times = pd.to_datetime(z["time"], unit="ns", utc=True)
    return times, list(z["coins"]), z["norm" if normalized else "raw"]


def assemble(group, times, cdir, starts, size, n_graphs, write=True, out_dir: Path = GRAPH_DIR):
    parts = [np.load(cdir / f"{s:07d}_{min(s + size, n_graphs):07d}.npz") for s in starts]
    t = np.concatenate([p["time"] for p in parts])
    if t.size and t[0] < 10**17:  # chunks written before the ns fix stored microseconds
        t = t * 1000
    assert np.array_equal(t, times.as_unit("ns").asi8), "chunk timestamps do not match the return index"
    for name in GROUP_OUTPUTS[group]:
        raw = np.concatenate([p[name] for p in parts])
        norm = normalize_offdiag(torch.from_numpy(raw).double()).float().numpy()
        if write:
            np.savez(out_dir / f"{name}.npz", time=t, coins=np.array(COINS), raw=raw, norm=norm,
                     params=json.dumps(PARAMS))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["rse", "granger", "te"], choices=list(GROUP_OUTPUTS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N graphs (timing); not written")
    ap.add_argument("--freq", choices=["10min", "daily"], default="10min")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = graph_dir(a.freq)
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "build.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ret = load_returns(a.freq)
    log(f"device={device} freq={a.freq} returns={ret.shape} groups={a.groups} limit={a.limit}")
    for g in a.groups:
        # a --limit run caches the same full-size chunks the full run uses (identical inputs and seeds)
        run_group(g, ret, device, a.limit, log, out_dir)
        log(f"[{g}] done")


if __name__ == "__main__":
    main()
