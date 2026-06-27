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
    y = []
    
    n = len(df_feat)
    for i in range(lookback, n - horizon + 1):
        # Lookback input demand history
        history = demand[i - lookback:i]
        X_demand.append(history)
        
        # Calendar features at the forecast origin
        origin_feat = df_feat.iloc[i - 1][["sin_hour", "cos_hour", "sin_dow", "cos_dow"]].values
        X_calendar.append(origin_feat)
        
        # Target sequence
        target = demand[i:i + horizon]
        y.append(target)
        
    X_demand = np.array(X_demand)
    X_calendar = np.array(X_calendar, dtype=np.float32)
    X = np.hstack([X_demand, X_calendar])
    y = np.array(y)
    return X, y
