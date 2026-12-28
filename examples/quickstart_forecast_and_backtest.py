"""Minimal standalone TradeIntel quickstart: synthetic candles, ML forecast, and paper risk sizing.

Run from the repository root:
    python examples/quickstart_forecast_and_backtest.py
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_benchmark import generate_synthetic_nse_series
from src.ml.features import FEATURE_COLUMNS, extract_ml_features
from src.ml.models import SoftmaxLogisticRegression
from src.ml.targets import PriceDirection, TargetConfig, create_forward_labels
from src.risk.models import ProductType, RiskBudgetConfig
from src.risk.position_sizing import calculate_position_size


def main() -> None:
    candles = generate_synthetic_nse_series(periods=250, seed=7)
    features = extract_ml_features(candles)
    labels, _ = create_forward_labels(candles, TargetConfig(horizon_bars=5, use_volatility_threshold=True))

    valid = (~features.isna().any(axis=1)) & labels.notna()
    X = features.loc[valid, FEATURE_COLUMNS].to_numpy(dtype=float)
    y = labels.loc[valid].astype(str).tolist()
    classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]

    # Chronological train/predict split (no look-ahead)
    split = int(len(X) * 0.8)
    model = SoftmaxLogisticRegression(l2_reg=0.05, random_state=7).fit(X[:split], y[:split], classes=classes)
    latest_probs = model.predict_proba(X[-1:])[0]

    print("Latest predicted probabilities (UP, DOWN, SIDEWAYS):", [round(float(p), 4) for p in latest_probs])

    # Paper-only ₹1,000 micro-capital sizing (max ₹10 nominal risk per trade)
    last_close = float(candles["close"].iloc[-1])
    stop_loss = round(last_close * 0.985, 2)
    target = round(last_close * 1.03, 2)
    sizing = calculate_position_size(
        entry_price=last_close,
        stop_loss_price=stop_loss,
        target_price=target,
        config=RiskBudgetConfig(account_equity=1000.0, risk_pct_per_trade=1.0, max_position_pct=20.0),
        product_type=ProductType.EQUITY_DELIVERY,
    )
    print(
        f"Paper sizing @ INR {last_close:.2f} | Qty={sizing.quantity} | "
        f"Est. Costs=INR {sizing.cost_breakdown.total_estimated_costs:.2f} | "
        f"Total Risk=INR {sizing.total_risk_inr:.2f}"
    )


if __name__ == "__main__":
    main()
