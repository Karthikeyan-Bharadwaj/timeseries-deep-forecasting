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