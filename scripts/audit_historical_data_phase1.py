"""
Phase 1 Audit of Historical Datasets for RELIANCE.NS, TCS.NS, and INFY.NS.
Verifies:
1. Canonical instrument IDs
2. Plausible OHLCV ranges
3. Duplicate and missing candles handling
4. Chronological monotonicity
5. Latest completed candle
6. Zero lookahead in features
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.quality import validate_market_data
from src.ml.features import extract_ml_features, FEATURE_COLUMNS


def run_data_audit():
    print("=" * 65)
    print("PHASE 1 HISTORICAL DATA & PIPELINE AUDIT")
    print("=" * 65)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)

    symbols = ["RELIANCE", "TCS", "INFY"]
    audit_results = {}

    for sym in symbols:
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)
        manifests = manifest_mgr.list_manifests(instrument_id=inst_id)
        active_manifest = manifests[0] if manifests else None

        print(f"\n[AUDITING INSTRUMENT: {sym}]")
        print(f"  Canonical ID    : {inst_id}")
        print(f"  Total Bars      : {len(candles)}")
        print(f"  Active Manifest : {active_manifest.dataset_id if active_manifest else 'None'}")
        print(f"  Source Provider : {active_manifest.source_provider if active_manifest else 'None'}")
        print(f"  Declared Synth  : {active_manifest.is_synthetic if active_manifest else 'None'}")

        # 1. Check plausible OHLCV
        min_p = candles[["open", "high", "low", "close"]].min().min()
        max_p = candles[["open", "high", "low", "close"]].max().max()
        min_vol = candles["volume"].min()
        max_vol = candles["volume"].max()
        print(f"  Price Range     : Rs {min_p:.2f} - Rs {max_p:.2f}")
        print(f"  Volume Range    : {int(min_vol):,} - {int(max_vol):,}")
        assert min_p > 100.0, f"Unrealistically low price for {sym}: {min_p}"
        assert max_p < 10000.0, f"Unrealistically high price for {sym}: {max_p}"
        assert min_vol >= 0, f"Negative volume found in {sym}"

        # 2. Check strict OHLC logic: High >= max(Open, Close) and Low <= min(Open, Close)
        q_rep = validate_market_data(candles, timeframe=Timeframe.D1, strict=True, is_synthetic=False)
        assert q_rep.is_valid, f"Quality violations in {sym}: {q_rep.errors}"
        print(f"  OHLC Consistency: 100% Valid (Strict)")

        # 3. Check chronological monotonicity & duplicates
        ts = pd.to_datetime(candles["timestamp"])
        assert ts.is_monotonic_increasing, f"{sym} timestamps not strictly increasing!"
        assert not ts.duplicated().any(), f"{sym} contains duplicate timestamps!"
        print(f"  Chronology      : Monotonic, 0 Duplicates")

        # 4. First and Latest Candle
        print(f"  First Bar       : {candles.iloc[0]['timestamp']} (Close: Rs {candles.iloc[0]['close']:.2f})")
        print(f"  Latest Bar      : {candles.iloc[-1]['timestamp']} (Close: Rs {candles.iloc[-1]['close']:.2f})")

        # 5. Feature extraction & lookahead test
        feats = extract_ml_features(candles)
        assert len(feats) == len(candles)
        # Check that feature at index i only depends on rows <= i
        test_idx = 100
        feat_orig = feats.iloc[test_idx].copy()

        # Mutate future bar 105
        candles_mutated = candles.copy()
        candles_mutated.loc[candles_mutated.index[105], "close"] = candles_mutated.loc[candles_mutated.index[105], "close"] * 2.0
        candles_mutated.loc[candles_mutated.index[105], "high"] = candles_mutated.loc[candles_mutated.index[105], "high"] * 2.0
        feats_mutated = extract_ml_features(candles_mutated)
        feat_after = feats_mutated.iloc[test_idx]

        np.testing.assert_allclose(feat_orig.values.astype(float), feat_after.values.astype(float), rtol=1e-7, atol=1e-7)
        print(f"  Leakage Check   : Verified strictly causal (mutating t+5 has zero effect on t)")

        audit_results[sym] = {
            "canonical_id": inst_id,
            "bars": len(candles),
            "start": str(candles.iloc[0]["timestamp"]),
            "end": str(candles.iloc[-1]["timestamp"]),
            "min_price": float(min_p),
            "max_price": float(max_p),
            "quality": "VALID",
            "leakage": "ZERO",
        }

    print("\n" + "=" * 65)
    print("PHASE 1 AUDIT COMPLETED: All 3 instruments pass all verification checks.")
    print("=" * 65)


if __name__ == "__main__":
    run_data_audit()
