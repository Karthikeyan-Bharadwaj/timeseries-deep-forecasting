"""Seeded synthetic hourly demand series with multiple seasonalities.

Mimics electricity/retail demand: an upward trend, a daily cycle (peaks in the
evening), a weekly cycle (weekdays > weekends), a holiday-style dip, and noise.
~2 years of hourly data so multi-horizon backtesting is meaningful.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def make(days: int = 730, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    t = np.arange(n)
    hour = t % 24
    dow = (t // 24) % 7

    trend = 100 + 0.01 * t
    daily = 20 * np.sin((hour - 8) / 24 * 2 * np.pi) + 10 * (hour > 17)
    weekly = -15 * np.isin(dow, [5, 6])             # weekend dip
    noise = rng.normal(0, 5, n)
    demand = trend + daily + weekly + noise
    demand = np.clip(demand, 10, None)

    start = pd.Timestamp("2024-01-01")
    ts = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame({"timestamp": ts, "demand": demand.round(2)})


def main() -> None:
    DATA.mkdir(exist_ok=True)
    df = make()
    df.to_csv(DATA / "demand.csv", index=False)
    print(f"Wrote {len(df)} hourly rows ({len(df)//24} days) -> {DATA/'demand.csv'}")


if __name__ == "__main__":
    main()
