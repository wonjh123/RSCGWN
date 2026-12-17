"""The only place metrics are computed. Inputs are RV levels (Actual_RV, Predicted_RV)."""
import numpy as np
import pandas as pd

QLIKE_FLOOR = 1e-12  # predictions are clipped here before QLIKE (avoids division by an exact 0)


def qlike(y, yhat):
    """RV/RV_hat - log(RV/RV_hat) - 1 (Patton 2011), per observation."""
    r = np.asarray(y) / np.clip(np.asarray(yhat), QLIKE_FLOOR, None)
    return r - np.log(r) - 1


def metrics(y, yhat) -> dict:
    """Paper eq. (19)-(20). MPE = 100/n Σ (y - ŷ)/y: positive = under-prediction, negative = over-prediction."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    return {
        "n": len(y),
        "MAE": np.mean(np.abs(e)),
        "MSE": np.mean(e ** 2),
        "MAPE": 100 * np.mean(np.abs(e) / y),
        "MPE": 100 * np.mean(e / y),
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
        "QLIKE": np.mean(qlike(y, yhat)),
    }


def ensemble(pred: pd.DataFrame) -> pd.DataFrame:
    """Seed-average prediction per (Model, Fold, Origin_Time, Coin)."""
    key = ["Model", "Fold", "Origin_Time", "Target_Start", "Target_End", "Coin", "Actual_RV"]
    return pred.groupby(key, as_index=False)["Predicted_RV"].mean()


def metric_table(pred: pd.DataFrame, by=("Model", "Coin")) -> pd.DataFrame:
    return pd.DataFrame([{**dict(zip(by, k if isinstance(k, tuple) else (k,))),
                          **metrics(g["Actual_RV"], g["Predicted_RV"])}
                         for k, g in pred.groupby(list(by))])
