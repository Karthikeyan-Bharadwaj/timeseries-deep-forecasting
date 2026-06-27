import numpy as np
import pandas as pd

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hour = df["timestamp"].dt.hour
    dow = df["timestamp"].dt.dayofweek
    
    df["sin_hour"] = np.sin(hour / 24.0 * 2.0 * np.pi)
    df["cos_hour"] = np.cos(hour / 24.0 * 2.0 * np.pi)
    df["sin_dow"] = np.sin(dow / 7.0 * 2.0 * np.pi)
    df["cos_dow"] = np.cos(dow / 7.0 * 2.0 * np.pi)
    return df

def make_windows(df: pd.DataFrame, lookback: int = 48, horizon: int = 24):
    df_feat = add_time_features(df)
    demand = df_feat["demand"].values
    
    X_demand = []
    X_calendar = []