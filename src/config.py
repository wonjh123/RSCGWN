"""Project-wide constants. Timestamps are UTC; 10-min bars are labelled by their END time."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_1M_DIR = ROOT / "data" / "raw" / "spot_1m_utc"
PROCESSED_DIR = ROOT / "data" / "processed"

COINS = ["BTC", "ADA", "BNB", "DOGE", "ETH", "SOL", "SUI", "TRX", "XLM", "XRP"]
TARGET_COIN = "BTC"

# Study window (paper Sec. 4.1: 2023-05-04 00:00 - 2025-06-30 23:59 UTC):
# 10-min bars whose END time lies in (STUDY_START, STUDY_END].
STUDY_START = pd.Timestamp("2023-05-04 00:00", tz="UTC")
STUDY_END = pd.Timestamp("2025-07-01 00:00", tz="UTC")

BAR = pd.Timedelta("10min")
BARS_PER_DAY = 144  # rolling RV window, input length T, target horizon H
