import numpy as np
import pandas as pd
from pathlib import Path

# We import torch conditionally to allow running the project without torch
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from features import make_windows

class LSTMForecaster(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, horizon=24):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, horizon)
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        out, (hn, cn) = self.lstm(x)
        out = out[:, -1, :] # Take last step hidden state
        out = self.fc(out)
        return out

def train_lstm(df, lookback=48, horizon=24, epochs=10, batch_size=32):
    if not HAS_TORCH:
        print("PyTorch is not installed. Cannot train LSTM model.")
        return None

    X, y = make_windows(df, lookback, horizon)
    
    # We only use demand history for LSTM (first 48 elements)
    X_demand = X[:, :lookback]
    # Reshape for LSTM: (batch_size, seq_len, input_dim)
    X_demand = X_demand[:, :, np.newaxis]
    
    # Chronological split
    split_idx = int(len(X_demand) * 0.8)
    X_train, X_test = X_demand[:split_idx], X_demand[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    