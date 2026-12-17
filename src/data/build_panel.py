"""Build the 10-min panel from raw 1-min parquet files.

Usage:
    python -I -m src.data.build_panel
Writes data/processed/{close,ret,rv,volume,zero_vol_1m}_10min.parquet and rv_daily.parquet.
"""
import json

from src.config import COINS, PROCESSED_DIR, RAW_1M_DIR, STUDY_END, STUDY_START
from src.data.bars import build_panel


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_panel(RAW_1M_DIR, COINS, STUDY_START, STUDY_END)
    for name, df in panel.items():
        fname = "rv_daily.parquet" if name == "rv_daily" else f"{name}_10min.parquet"
        df.to_parquet(PROCESSED_DIR / fname)

    ret, rv = panel["ret"], panel["rv"]
    meta = {
        "coins": COINS,
        "time_label": "10-min bar END time, UTC",
        "first_bar": str(ret.index[0]),
        "last_bar": str(ret.index[-1]),
        "n_bars": len(ret),
        "first_valid_rv": str(rv.dropna().index[0]),
        "ret_nan": {c: int(v) for c, v in ret.isna().sum().items()},
        "rv_daily_first_last": [str(panel["rv_daily"].index[0].date()), str(panel["rv_daily"].index[-1].date())],
    }
    (PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
