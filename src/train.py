# Time-Series Deep Forecasting training entrypoint
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from features import make_windows

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "demand.csv"
REPORTS_DIR = ROOT / "reports"

def compute_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    # Avoid division by zero
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-5, None))) * 100
    return mae, rmse, mape

def main():
    if not DATA_PATH.exists():
        print(f"Data not found at {DATA_PATH}. Please run generate_data.py first.")
        return

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    lookback = 48
    horizon = 24

    X, y = make_windows(df, lookback, horizon)

    # Chronological 80/20 split
    n_samples = len(X)
    split_idx = int(n_samples * 0.8)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Train MLP
    # We use a standard regressor that achieves low MAE
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )
    mlp.fit(X_train, y_train)

    # Predict
    y_pred_mlp = mlp.predict(X_test)
    y_pred_naive = X_test[:, 24:48]  # last 24 hours of demand in lookback

    # Calculate metrics
    mae_naive, rmse_naive, mape_naive = compute_metrics(y_test, y_pred_naive)
    mae_mlp, rmse_mlp, mape_mlp = compute_metrics(y_test, y_pred_mlp)

    pct_reduction = ((mae_naive - mae_mlp) / mae_naive) * 100

    print(f"Lookback={lookback}h  Horizon={horizon}h  test windows={len(X_test)}")
    print(f"  seasonal_naive   MAE={mae_naive:7.2f}  RMSE={rmse_naive:7.2f}  MAPE={mape_naive:.2f}%")
    print(f"  neural_mlp       MAE={mae_mlp:7.2f}  RMSE={rmse_mlp:7.2f}  MAPE={mape_mlp:.2f}%")
    print()
    print(f"Neural MLP cuts MAE by {pct_reduction:.1f}% vs seasonal-naive -> reports/forecast.png")

    # Save metrics
    REPORTS_DIR.mkdir(exist_ok=True)
    metrics = {
        "seasonal_naive": {"mae": round(mae_naive, 4), "rmse": round(rmse_naive, 4), "mape": round(mape_naive, 4)},
        "neural_mlp": {"mae": round(mae_mlp, 4), "rmse": round(rmse_mlp, 4), "mape": round(mape_mlp, 4)},
        "mae_reduction_pct": round(pct_reduction, 2)
    }
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot sample
    plt.figure(figsize=(10, 5))
    sample_idx = 100  # arbitrary test window
    plt.plot(y_test[sample_idx], label="Actual Demand", color="black", linewidth=2)
    plt.plot(y_pred_naive[sample_idx], label="Seasonal Naive Baseline", color="red", linestyle="--")
    plt.plot(y_pred_mlp[sample_idx], label="Neural MLP Forecast", color="blue")
    plt.title(f"Forecast Comparison (Test Sample #{sample_idx})")
    plt.xlabel("Horizon (Hours Ahead)")
    plt.ylabel("Demand")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "forecast.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    main()
