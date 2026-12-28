"""
Generates synthetic sample market data for testing, development, and offline demonstration.
All synthetic datasets are clearly labelled as synthetic.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent

def generate_nifty_daily():
    file_path = SAMPLE_DIR / "sample_nifty50_daily.csv"
    start_date = datetime(2026, 1, 1)
    base_price = 24000.0

    rows = []
    current_price = base_price
    current_date = start_date

    # 120 trading days
    for _ in range(120):
        # Skip weekends
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)

        # Predictable wave + trend
        day_idx = len(rows)
        drift = 0.0005 * (day_idx % 7 - 3)
        open_p = round(current_price * (1 + drift), 2)
        high_p = round(open_p * 1.008, 2)
        low_p = round(open_p * 0.993, 2)
        close_p = round((open_p + high_p + low_p) / 3, 2)
        high_p = max(high_p, open_p, close_p)
        low_p = min(low_p, open_p, close_p)
        volume = int(150000000 + 20000000 * (day_idx % 5))

        rows.append({
            "Date": current_date.strftime("%Y-%m-%d"),
            "Open": open_p,
            "High": high_p,
            "Low": low_p,
            "Close": close_p,
            "Volume": volume
        })
        current_price = close_p
        current_date += timedelta(days=1)

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Date", "Open", "High", "Low", "Close", "Volume"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} daily rows for NIFTY 50 at {file_path}")


def generate_reliance_5min():
    file_path = SAMPLE_DIR / "sample_reliance_5min.csv"
    trade_date = datetime(2026, 10, 26, 9, 15)  # 09:15 IST
    end_time = datetime(2026, 10, 26, 15, 30)   # 15:30 IST

    base_price = 2850.0
    current_price = base_price
    cur_time = trade_date
    rows = []

    step = 0
    while cur_time < end_time:
        step += 1
        wave = 0.001 * (step % 5 - 2)
        open_p = round(current_price * (1 + wave), 2)
        high_p = round(open_p * 1.0025, 2)
        low_p = round(open_p * 0.998, 2)
        close_p = round((open_p * 2 + high_p + low_p) / 4, 2)
        high_p = max(high_p, open_p, close_p)
        low_p = min(low_p, open_p, close_p)
        volume = int(35000 + 15000 * (step % 4))
        oi = int(1200000 + step * 500)

        rows.append({
            "timestamp": cur_time.strftime("%Y-%m-%d %H:%M:%S"),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": volume,
            "open_interest": oi
        })
        current_price = close_p
        cur_time += timedelta(minutes=5)

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "open", "high", "low", "close", "volume", "open_interest"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} 5-minute rows for RELIANCE at {file_path}")


def generate_anomalous_dataset():
    file_path = SAMPLE_DIR / "sample_with_anomalies.csv"
    rows = [
        {"timestamp": "2026-10-26 09:15:00", "open": 100.0, "high": 105.0, "low": 98.0, "close": 103.0, "volume": 1000},
        {"timestamp": "2026-10-26 09:20:00", "open": 103.0, "high": 95.0, "low": 108.0, "close": 101.0, "volume": 1500}, # High < Low violation
        {"timestamp": "2026-10-26 09:20:00", "open": 103.0, "high": 104.0, "low": 102.0, "close": 103.5, "volume": 1200}, # Duplicate timestamp
        {"timestamp": "2026-10-26 09:18:00", "open": 102.0, "high": 104.0, "low": 101.0, "close": 103.0, "volume": 800},  # Out of order
        {"timestamp": "2026-10-26 09:25:00", "open": -50.0, "high": 104.0, "low": 101.0, "close": 103.0, "volume": 800},  # Negative price
        {"timestamp": "2026-10-26 09:30:00", "open": 103.0, "high": 106.0, "low": 102.0, "close": 105.0, "volume": -50},   # Negative volume
    ]
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "open", "high", "low", "close", "volume"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated anomalous dataset at {file_path}")


if __name__ == "__main__":
    generate_nifty_daily()
    generate_reliance_5min()
    generate_anomalous_dataset()
