"""Rebuild every table and figure of the paper from results/<Model>/seed*.csv.

Usage: python -m src.eval.make_tables  -> tables/*.csv (numbers), tables/*.md (formatted), tables/*.png
Models that have not been run yet are listed as missing and skipped. All metrics come from src/eval/metrics.py.

  Table 2   descriptive statistics of daily log returns and daily RV
  Table 3   main comparison (Panel A standard metrics, Panel B co-jump QLIKE metrics), BTC, 757 days
  Table 4   graph-group ablation (RSE only / Causal only / RSE + Causal)
  Table 5   fusion design ablation (Adjacency / Representation x Equal / Learned)
  Table 6   DM (HLN, Newey-West) and Wilcoxon tests on QLIKE of the 20-seed ensemble, Holm per block
  Table 7   high-volatility days (RV >= q90 / q95 / q99)
  Table 8   bull / bear regimes (BTC 00:00 price vs MA20)
  Table 9   10-minute vs daily data on the common evaluation days
  Figure 2  daily co-jump intensity;  Figure 3  RSCGWN gate weights and TailScore
  Appendix  per-altcoin results
Deep-learning models: mean ± std over seeds of the per-seed metric; statistical models: single value.
"""
import numpy as np
import pandas as pd

from src.config import COINS, PROCESSED_DIR, ROOT, TARGET_COIN
from src.eval.io import RESULTS_DIR, read_predictions
from src.eval.metrics import ensemble, metrics, qlike
from src.eval.stats_tests import dm_hln, holm, wilcoxon
from src.eval.subsets import bull_bear, cojump_intensity, cojump_metrics, high_vol_mask

OUT = ROOT / "tables"
GRAPHS = ["pe", "ae", "gnole", "granger", "te", "ete"]
GNAME = {"pe": "PE", "ae": "AE", "gnole": "GNOLE", "granger": "Granger", "te": "TE", "ete": "ETE"}
STAT = ["GARCH", "HAR"]
DISPLAY = {"GARCH": "GARCH(1,1)", "HAR": "HAR-RV", "LSTM": "LSTM", "RSCGWN": "RSCGWN",
           "RSCGWN-RSE": "RSCGWN_RSE", "RSCGWN-Causal": "RSCGWN_causal", "RSCGWN-AdjEqual": "Adj-Equal",
           "RSCGWN-RepEqual": "Rep-Equal", "RSCGWN-RepLearned": "Rep-Learned", "Persistence": "Persistence",
           **{f"GWN-{g}": f"GWN_{GNAME[g]}" for g in GRAPHS}, **{f"DynGWN-{g}": f"DynGWN_{GNAME[g]}" for g in GRAPHS}}
STD_METRICS = ["MAE", "MSE", "MAPE", "MPE", "R2"]
CJ_METRICS = ["Overall QLIKE", "Co-jump QLIKE", "Co-jump Weighted Loss"]
_cache: dict = {}
missing: set = set()


def disp(m: str) -> str:
    base, _, suf = m.partition("@")
    return DISPLAY.get(base, base) + (f" ({suf})" if suf else "")


def load(model: str, coin: str = TARGET_COIN) -> pd.DataFrame | None:
    if (model, coin) not in _cache:
        if not any((RESULTS_DIR / model).glob("seed*.csv")):
            missing.add(model)
            _cache[(model, coin)] = None
        else:
            d = read_predictions(model)
            d = d[d["Coin"] == coin].copy()
            d["Day"] = d["Origin_Time"].dt.tz_localize(None).dt.normalize()
            _cache[(model, coin)] = d
    return _cache[(model, coin)]


def per_seed(model, coin=TARGET_COIN, day_mask=None, cojump=False) -> pd.DataFrame | None:
    """One row of metrics per seed; day_mask(days, actual) -> bool selects evaluation days."""
    d = load(model, coin)
    if d is None:
        return None
    rows = []
    for seed, g in d.groupby("Seed"):
        g = g.sort_values("Origin_Time")
        y, yh, days = g["Actual_RV"].to_numpy(), g["Predicted_RV"].to_numpy(), pd.DatetimeIndex(g["Day"])
        m = np.ones(len(y), bool) if day_mask is None else day_mask(days, y)
        r = metrics(y[m], yh[m])
        if cojump:
            r.update(cojump_metrics(days[m], y[m], yh[m]))
        rows.append({"Seed": seed, **r})
    return pd.DataFrame(rows)


def summary(models, cols, **kw) -> pd.DataFrame:
    """Long numeric table: Model, metric_mean, metric_std, n_seeds."""
    out = []
    for m in models:
        s = per_seed(m, **kw)
        if s is None:
            continue
        row = {"Model": disp(m), "n_seeds": len(s), "n_days": int(s["n"].iloc[0])}
        for c in cols:
            row[f"{c}_mean"] = s[c].mean()
            row[f"{c}_std"] = s[c].std(ddof=1) if len(s) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def fmt(v, metric):
    if not np.isfinite(v):
        return ""
    if metric in ("MAPE", "MPE", "MAPE (%)", "MPE (%)"):
        return f"{v:.2f}"
    if metric == "R2":
        return f"{v:.4f}"
    return f"{v:.2E}"


def to_md(tab: pd.DataFrame, cols, title: str) -> str:
    if tab.empty:
        return f"### {title}\n\n(no results yet)\n"
    head = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    lines = []
    for _, r in tab.iterrows():
        cells = []
        for c in cols:
            mu, sd = r[f"{c}_mean"], r[f"{c}_std"]
            cells.append(fmt(mu, c) + (f" ± {fmt(sd, c)}" if np.isfinite(sd) else ""))
        lines.append(f"| {r['Model']} | " + " | ".join(cells) + " |")
    return f"### {title}\n\n" + head + "\n".join(lines) + "\n"


def write(name: str, parts: list[tuple[str, pd.DataFrame, list]], note: str = ""):
    md, csv = [], []
    for title, tab, cols in parts:
        md.append(to_md(tab, cols, title))
        if not tab.empty:
            csv.append(tab.assign(Panel=title))
    (OUT / f"{name}.md").write_text("\n".join(md) + (f"\n{note}\n" if note else ""), encoding="utf-8")
    if csv:
        pd.concat(csv).to_csv(OUT / f"{name}.csv", index=False)


def best_by_r2(models) -> str | None:
    best, val = None, -np.inf
    for m in models:
        s = per_seed(m)
        if s is not None and s["R2"].mean() > val:
            best, val = m, s["R2"].mean()
    return best


# ---------------------------------------------------------------- tables
def table2():
    from scipy import stats
    from statsmodels.tsa.stattools import adfuller
    from src.data.samples import daily_panel, load_panel
    r_day, rv_day = daily_panel(*load_panel())
    rows = []
    for c in sorted(COINS):
        for kind, x in [("log return", r_day[c]), ("RV", rv_day[c])]:
            x = x.dropna().to_numpy()
            jb = stats.jarque_bera(x)
            adf = adfuller(x, autolag="AIC")
            rows.append({"Ticker": c, "Series": kind, "Mean": x.mean(), "Max": x.max(), "Min": x.min(),
                         "Std.": x.std(ddof=1), "Skewness": stats.skew(x), "Kurtosis": stats.kurtosis(x),
                         "Jarque-Bera": jb.statistic, "JB p": jb.pvalue, "ADF": adf[0], "ADF p": adf[1], "n": len(x)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table2_descriptive.csv", index=False)
    star = lambda p: "*" if p < 0.01 else ""
    md = ["| Ticker | Series | Mean | Max | Min | Std. | Skewness | Kurtosis | Jarque-Bera | ADF |", "|---" * 10 + "|"]
    for _, r in t.iterrows():
        md.append(f"| {r['Ticker']} | {r['Series']} | {r['Mean']:.4f} | {r['Max']:.4f} | {r['Min']:.4f} | {r['Std.']:.4f} | "
                  f"{r['Skewness']:.4f} | {r['Kurtosis']:.4f} | {r['Jarque-Bera']:.2f}{star(r['JB p'])} | "
                  f"{r['ADF']:.2f}{star(r['ADF p'])} |")
    (OUT / "table2_descriptive.md").write_text(
        f"### Table 2: daily log returns and daily RV (value at 00:00 UTC), {r_day.index[0].date()} - "
        f"{r_day.index[-1].date()} (row label = END of the day), n = {len(r_day)}\n\n" + "\n".join(md) +
        "\n\nKurtosis = excess kurtosis. * = significant at 1%.\n", encoding="utf-8")


def table3():
    nongraph = STAT + ["LSTM"]
    gwn, dyn = [f"GWN-{g}" for g in GRAPHS], [f"DynGWN-{g}" for g in GRAPHS]
    models = nongraph + gwn + dyn + ["RSCGWN"]
    a = summary(models, STD_METRICS)
    b = summary(models, CJ_METRICS, cojump=True)
    extra = summary(["Persistence"], STD_METRICS + ["QLIKE"])
    write("table3_main", [("Panel A: Standard Metrics", a, STD_METRICS),
                          ("Panel B: Co-jump QLIKE Metrics", b, CJ_METRICS),
                          ("Sanity reference (not in the paper): Persistence", extra, STD_METRICS + ["QLIKE"])])


def table4():
    models = ["RSCGWN-RSE", "RSCGWN-Causal", "RSCGWN"]
    write("table4_graph_groups", [("Panel A: Standard Metrics", summary(models, STD_METRICS), STD_METRICS),
                                  ("Panel B: Co-jump QLIKE Metrics", summary(models, CJ_METRICS, cojump=True), CJ_METRICS)])


def table5():
    models = ["RSCGWN-AdjEqual", "RSCGWN", "RSCGWN-RepEqual", "RSCGWN-RepLearned"]
    cols = ["QLIKE"] + STD_METRICS
    write("table5_fusion", [("Fusion design (Adjacency-Learned = RSCGWN)", summary(models, cols), cols)])


def ensemble_loss(model, days=None):
    d = load(model)
    if d is None:
        return None
    e = ensemble(d.assign(Model=model)).sort_values("Origin_Time")
    e["Day"] = e["Origin_Time"].dt.tz_localize(None).dt.normalize()
    if days is not None:
        e = e[e["Day"].isin(days)]
    return pd.Series(qlike(e["Actual_RV"], e["Predicted_RV"]), index=e["Day"].to_numpy())


def table6():
    ref = ensemble_loss("RSCGWN")
    if ref is None:
        write("table6_tests", [("Table 6", pd.DataFrame(), [])])
        return
    blocks = [["GARCH", "HAR", "LSTM", best_by_r2([f"GWN-{g}" for g in GRAPHS]), best_by_r2([f"DynGWN-{g}" for g in GRAPHS])],
              ["RSCGWN-RSE", "RSCGWN-Causal"], ["RSCGWN-AdjEqual", "RSCGWN-RepEqual", "RSCGWN-RepLearned"]]
    rows = []
    for bi, block in enumerate(blocks, 1):
        res = []
        for m in [x for x in block if x]:
            l = ensemble_loss(m)
            if l is None:
                continue
            l = l.reindex(ref.index)
            dm, p_dm = dm_hln(ref.to_numpy(), l.to_numpy())
            w, p_w = wilcoxon(ref.to_numpy(), l.to_numpy())
            res.append({"Block": bi, "Baseline": disp(m), "DM stat": dm, "DM p": p_dm, "Wilcoxon stat": w, "Wilcoxon p": p_w})
        if res:
            r = pd.DataFrame(res)
            r["DM p_Holm"], r["Wilcoxon p_Holm"] = holm(r["DM p"].tolist()), holm(r["Wilcoxon p"].tolist())
            rows.append(r)
    t = pd.concat(rows) if rows else pd.DataFrame()
    t.to_csv(OUT / "table6_tests.csv", index=False)
    star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    pfmt = lambda p: ("<0.001" if p < 0.001 else f"{p:.3f}") + star(p)
    md = ["| Block | Baseline | DM stat | DM p_Holm | Wilcoxon stat | Wilcoxon p_Holm |", "|---|---|---|---|---|---|"]
    md += [f"| {r['Block']} | {r['Baseline']} | {r['DM stat']:.3f} | {pfmt(r['DM p_Holm'])} | {r['Wilcoxon stat']:,.0f} | "
           f"{pfmt(r['Wilcoxon p_Holm'])} |" for _, r in t.iterrows()]
    n = len(ref)
    (OUT / "table6_tests.md").write_text(
        f"### Table 6: RSCGWN vs comparison models, daily QLIKE of the seed-ensemble forecast, n = {n} days\n\n"
        + "\n".join(md) + f"\n\nDM: HLN-corrected, Newey-West lag floor(n^(1/3)) = {int(np.floor(n ** (1 / 3)))}; "
        "negative = lower loss for RSCGWN. Holm within each block.\n", encoding="utf-8")


def compare_models():
    return [m for m in ["GARCH", "HAR", "LSTM", best_by_r2([f"GWN-{g}" for g in GRAPHS]),
                        best_by_r2([f"DynGWN-{g}" for g in GRAPHS]), "RSCGWN"] if m]


def table7():
    cols = ["QLIKE"] + STD_METRICS
    parts = []
    for q, name in [(0.90, "Panel A: RV >= q90 (Top 10%)"), (0.95, "Panel B: RV >= q95 (Top 5%)"),
                    (0.99, "Panel C: RV >= q99 (Top 1%)")]:
        parts.append((name, summary(compare_models(), cols, day_mask=lambda d, y, q=q: high_vol_mask(y, q)), cols))
    write("table7_high_vol", parts, "Thresholds: quantiles of the actual BTC RV over the evaluation days.")


def table8():
    cols = ["QLIKE"] + STD_METRICS
    parts = [(f"Panel {p}: {r.capitalize()} Market",
              summary(compare_models(), cols, day_mask=lambda d, y, r=r: bull_bear(d) == r), cols)
             for p, r in [("A", "bull"), ("B", "bear")]]
    d = load("HAR")
    note = ""
    if d is not None:
        reg = bull_bear(pd.DatetimeIndex(d["Day"].unique()))
        note = f"Bull days: {(reg == 'bull').sum()}, bear days: {(reg == 'bear').sum()}."
    write("table8_regimes", parts, note)


def table9():
    daily = load("HAR@daily")
    if daily is None:
        write("table9_frequency", [("Table 9", pd.DataFrame(), [])])
        return
    days = set(daily["Day"])
    mask = lambda d, y: np.isin(d, list(days))
    base = ["GARCH", "HAR", "LSTM", best_by_r2([f"GWN-{g}" for g in GRAPHS]), best_by_r2([f"DynGWN-{g}" for g in GRAPHS]), "RSCGWN"]
    base = [m for m in base if m]
    ten = summary(base, STD_METRICS, day_mask=mask)
    ten_cj = summary(base, CJ_METRICS, day_mask=mask, cojump=True)
    dm = [m + "@daily" for m in base]
    write("table9_frequency", [(f"Panel A, 10-minute data ({len(days)} days)", ten, STD_METRICS),
                               ("Panel A, daily data", summary(dm, STD_METRICS), STD_METRICS),
                               ("Panel B, 10-minute data", ten_cj, CJ_METRICS),
                               ("Panel B, daily data", summary(dm, CJ_METRICS, cojump=True), CJ_METRICS)],
          "Co-jump QLIKE uses the top 20% of the co-jump intensity within the common evaluation days.")


def appendix():
    models = STAT + ["LSTM"] + [f"GWN-{g}" for g in GRAPHS] + [f"DynGWN-{g}" for g in GRAPHS] + ["RSCGWN"]
    cols = ["QLIKE"] + STD_METRICS
    parts = [(f"{c}", summary(models, cols, coin=c), cols) for c in COINS if c != TARGET_COIN]
    write("appendix_altcoins", parts)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.eval.cojump import daily_intensity
    I = daily_intensity()["I"]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.bar(I.index, I.to_numpy(), width=1.0, color="#7fb3d5")
    ax.set_ylabel("Co-jump intensity (bins/day)")
    ax.set_xlim(I.index[0], I.index[-1])
    fig.tight_layout()
    fig.savefig(OUT / "figure2_cojump_intensity.png", dpi=200)
    plt.close(fig)
    files = sorted((RESULTS_DIR / "RSCGWN").glob("gate_seed*.csv"))
    if not files:
        missing.add("RSCGWN gate weights")
        return
    g = pd.concat([pd.read_csv(f) for f in files])
    g["time"] = pd.to_datetime(g["time"], utc=True)
    g = g.groupby("time")[GRAPHS + ["TailScore"]].mean()                  # mean over seeds
    g.to_csv(OUT / "figure3_gate_weights.csv")
    colors = ["#b5573f", "#e0975e", "#f2d2a2", "#2f6e8a", "#6aaac2", "#b8dde3"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(g.index, *[g[k].to_numpy() for k in GRAPHS], labels=[GNAME[k] for k in GRAPHS], colors=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Gate weight")
    ax2 = ax.twinx()
    ax2.plot(g.index, g["TailScore"].to_numpy(), color="black", lw=0.6, label="TailScore")
    ax2.set_ylabel("TailScore")
    ax.legend(loc="upper right", ncol=2, title="RSE / Causal", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figure3_gate_weights.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    for f in (table2, table3, table4, table5, table6, table7, table8, table9, appendix, figures):
        f()
        print(f"{f.__name__} done", flush=True)
    if missing:
        print("missing results (skipped):", ", ".join(sorted(missing)))
    (OUT / "MISSING.txt").write_text("\n".join(sorted(missing)) + "\n" if missing else "", encoding="utf-8")


if __name__ == "__main__":
    main()
