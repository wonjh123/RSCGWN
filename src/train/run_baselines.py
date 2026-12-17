"""Run the statistical baselines over all folds -> results/<Model>/seed0.csv (paper Sec. 4.3).

Usage:
    python -m src.train.run_baselines                   # 10-min setting: HAR-RV, GARCH(1,1), Persistence
    python -m src.train.run_baselines --setting daily   # daily setting (Sec. 5.6): HAR-RV@daily, GARCH@daily
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import COINS, STUDY_START
from src.data.samples import (DAILY_TRAIN_DAYS, DAY, daily_folds, daily_panel, fold_origins, load_panel,
                              make_folds, origin_table, reference_target_table, targets)
from src.eval.io import RESULTS_DIR, write_predictions
from src.eval.metrics import metric_table
from src.models.baselines import garch, har, persistence


def long(fold, te, pred, y):
    return pd.concat([pd.DataFrame({"Fold": fold, "Origin_Time": te["Origin_Time"].to_numpy(), "Coin": c,
                                    "Actual_RV": y[:, ci], "Predicted_RV": pred[:, ci]})
                      for ci, c in enumerate(COINS)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["10min", "daily"], default="10min")
    a = ap.parse_args()
    ret, rv = load_panel()
    R = rv.to_numpy()
    origins = origin_table(rv.index, rv)
    r_day, rv_day = daily_panel(ret, rv)
    midnight_rows = np.flatnonzero(rv.index.isin(rv_day.index))            # 00:00 rows with a valid RV
    if a.setting == "10min":
        folds, suffix = make_folds(origins), ""
        est_start = STUDY_START                                              # data start
        names = ["HAR", "GARCH", "Persistence"]
    else:
        folds, suffix = daily_folds(origins, rv_day.index), "@daily"
        est_start = folds[0].test_start - DAILY_TRAIN_DAYS * DAY             # first window = 180 days
        names = ["HAR", "GARCH"]
    ref = reference_target_table([f.fold for f in folds])
    out = {m: [] for m in names}
    garch_info = {}
    for f in folds:
        _, te = fold_origins(origins, f)
        te_pos = te["pos"].to_numpy()
        y = targets(te, rv)
        # estimation origins: midnights in [est_start, D_k - 1 day] (their next-day RV is observed by D_k)
        t_mid = rv.index[midnight_rows]
        est_pos = midnight_rows[(t_mid >= est_start) & (t_mid <= f.test_start - DAY)]
        out["HAR"].append(long(f.fold, te, har(R, est_pos, te_pos), y))
        cal_pos = est_pos[rv.index[est_pos] > est_start]                   # origins inside the GARCH sample
        cal_t, cal_y = rv.index[cal_pos], R[cal_pos + 144]
        if a.setting == "10min":
            g, info = garch(ret, est_start, f.test_start, cal_t, cal_y, pd.DatetimeIndex(te["Origin_Time"]), 144)
            out["Persistence"].append(long(f.fold, te, persistence(R, te_pos), y))
        else:
            g, info = garch(r_day, est_start, f.test_start, cal_t, cal_y, pd.DatetimeIndex(te["Origin_Time"]), 1)
        garch_info[f.fold] = info
        out["GARCH"].append(long(f.fold, te, g, y))
        print(f"fold {f.fold:2d} estimation {est_start.date()}..{f.test_start.date()} ({len(est_pos)} days) "
              f"test {f.test_start.date()}..{f.test_end.date()} ({len(te)}) GARCH c(BTC)={info['BTC']['c']:.3f}",
              flush=True)
    for m, parts in out.items():
        write_predictions(pd.concat(parts), m + suffix, 0, ref)
    (RESULTS_DIR / f"GARCH{suffix}" / "fit_info.json").write_text(json.dumps(garch_info, indent=1, default=float))
    nonconv = sum(v["convergence_flag"] != 0 for fi in garch_info.values() for v in fi.values())
    print(f"GARCH non-converged fits: {nonconv}/{len(folds) * len(COINS)}")
    allp = pd.concat([pd.concat(p).assign(Model=m) for m, p in out.items()])
    tab = metric_table(allp)
    pd.set_option("display.width", 200)
    print(tab[tab["Coin"] == "BTC"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
