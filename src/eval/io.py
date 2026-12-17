"""Common prediction-CSV format for every model: results/<Model>/seed<k>.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT

RESULTS_DIR = ROOT / "results"
COLUMNS = ["Model", "Seed", "Fold", "Origin_Time", "Target_Start", "Target_End", "Coin",
           "Actual_RV", "Predicted_RV"]
EPS = 1e-6


def inverse_log_target(z: np.ndarray, mean, std) -> np.ndarray:
    """Standardised log(RV + 1e-6) -> RV level: exp(z*std + mean) - 1e-6, clipped at 0."""
    return np.clip(np.exp(z * std + mean) - EPS, 0.0, None)


def write_predictions(df: pd.DataFrame, model: str, seed: int, reference: pd.DataFrame) -> Path:
    """Validate against the reference target table and write. `df` needs Fold, Origin_Time, Coin,
    Predicted_RV (+ optionally the other columns, which must then equal the reference)."""
    key = ["Fold", "Origin_Time", "Coin"]
    out = reference.merge(df[key + ["Predicted_RV"]], on=key, how="left", validate="one_to_one")
    assert len(df) == len(reference), f"{model}: {len(df)} rows vs reference {len(reference)}"
    assert out["Predicted_RV"].notna().all(), f"{model}: missing predictions"
    assert np.isfinite(out["Predicted_RV"]).all() and (out["Predicted_RV"] >= 0).all()
    if "Actual_RV" in df:
        chk = reference.merge(df[key + ["Actual_RV"]], on=key, suffixes=("", "_m"))
        assert (chk["Actual_RV"] == chk["Actual_RV_m"]).all(), f"{model}: Actual_RV differs from reference"
    out.insert(0, "Seed", seed)
    out.insert(0, "Model", model)
    out = out[COLUMNS]
    path = RESULTS_DIR / model / f"seed{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.10e")
    return path


def read_predictions(model: str, seed: int | None = None) -> pd.DataFrame:
    files = sorted((RESULTS_DIR / model).glob("seed*.csv")) if seed is None else [RESULTS_DIR / model / f"seed{seed}.csv"]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ["Origin_Time", "Target_Start", "Target_End"]:
        df[c] = pd.to_datetime(df[c], utc=True)
    return df
