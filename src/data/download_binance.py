"""Download Binance spot 1m klines (data.binance.vision monthly zips) and build UTC parquet files.

Usage:
    python -I src/data/download_binance.py --out data/raw --start 2023-05 --end 2025-06

Outputs:
    <out>/zips/{SYM}-1m-{YYYY-MM}.zip        verified against the published SHA256 CHECKSUM
    <out>/spot_1m_utc/{COIN}.parquet          columns: open_time (UTC, tz-aware, bar OPEN time),
                                              open, high, low, close, volume, quote_volume, n_trades
Note: Binance switched spot kline timestamps from milliseconds to microseconds from 2025-01-01;
both are handled here.
"""
import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

COINS = ["BTC", "ADA", "BNB", "DOGE", "ETH", "SOL", "SUI", "TRX", "XLM", "XRP"]
BASE = "https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "n_trades", "taker_base", "taker_quote", "ignore"]


def months(start: str, end: str):
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def fetch(url: str, retries: int = 5) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            print(f"  retry {i + 1} {url}: {e}", file=sys.stderr)
            time.sleep(2 ** i)


def download(sym: str, ym: str, zdir: Path) -> Path:
    url = BASE.format(sym=sym, ym=ym)
    path = zdir / f"{sym}-1m-{ym}.zip"
    expected = fetch(url + ".CHECKSUM").decode().split()[0].lower()
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return path
    data = fetch(url)
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise RuntimeError(f"checksum mismatch {path.name}: {got} != {expected}")
    path.write_bytes(data)
    return path


def to_utc(ts: pd.Series) -> pd.Series:
    # ms ~1.7e12, us ~1.7e15; minute-bar open times are exact multiples of 1000 us
    ms = ts.where(ts < 10**14, ts // 1000)
    return pd.to_datetime(ms, unit="ms", utc=True)


def read_zip(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLS, compression="zip")
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():  # some files ship a header row
        df = df.iloc[1:]
    df["open_time"] = to_utc(df["open_time"].astype("int64"))
    keep = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "n_trades"]
    df = df[keep].copy()
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2023-05")
    ap.add_argument("--end", default="2025-06")
    ap.add_argument("--coins", nargs="*", default=COINS)
    a = ap.parse_args()

    out = Path(a.out)
    zdir, pdir = out / "zips", out / "spot_1m_utc"
    zdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    for coin in a.coins:
        sym = f"{coin}USDT"
        parts = []
        for ym in months(a.start, a.end):
            parts.append(read_zip(download(sym, ym, zdir)))
        df = pd.concat(parts).sort_values("open_time")
        dup = df["open_time"].duplicated().sum()
        df = df.drop_duplicates("open_time").reset_index(drop=True)
        full = pd.date_range(df["open_time"].iloc[0], df["open_time"].iloc[-1], freq="1min")
        missing = len(full) - len(df)
        df.to_parquet(pdir / f"{coin}.parquet", index=False)
        print(f"{coin}: rows={len(df)} first={df['open_time'].iloc[0]} last={df['open_time'].iloc[-1]} "
              f"dups_dropped={dup} missing_minutes={missing}", flush=True)


if __name__ == "__main__":
    main()
