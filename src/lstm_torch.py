# PyTorch LSTM sequence model training module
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
    
    # Convert to torch tensors
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = LSTMForecaster(input_dim=1, hidden_dim=64, num_layers=2, horizon=horizon)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")
        
    # Evaluate
    model.eval()
    with torch.no_grad():
        test_x_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_pred = model(test_x_tensor).numpy()
        
    mae = np.mean(np.abs(y_test - y_pred))
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    print(f"LSTM Test Evaluation -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    return model

if __name__ == "__main__":
    if HAS_TORCH:
        print("PyTorch LSTM script entrypoint.")
        ROOT = Path(__file__).resolve().parents[1]
        DATA_PATH = ROOT / "data" / "demand.csv"
        if DATA_PATH.exists():
            df = pd.read_csv(DATA_PATH)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            train_lstm(df, epochs=5)
        else:
            print("Data file not found. Run generate_data.py first.")
    else:
        print("PyTorch not found. Install torch package to run the LSTM forecaster.")
