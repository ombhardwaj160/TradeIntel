"""
Tests for Parquet Storage Engine, Atomic Writes, Idempotency, and Manifest Tracking.
"""

from datetime import datetime, timezone, timedelta
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager, DatasetManifest, compute_file_sha256
from src.data.repository import MarketDataRepository
from src.data.instrument_registry import InstrumentRegistry
from config.settings import SAMPLES_DIR, DEFAULT_TIMEZONE


def make_sample_df(start_hour=9, count=5, base_price=100.0, tz=timezone.utc):
    rows = []
    base_dt = datetime(2026, 10, 26, start_hour, 15, tzinfo=tz)
    for i in range(count):
        t = base_dt + timedelta(minutes=5 * i)
        rows.append({
            "timestamp": t,
            "open": base_price + i,
            "high": base_price + i + 2,
            "low": base_price + i - 1,
            "close": base_price + i + 1,
            "volume": 1000.0 + i * 100,
            "open_interest": 50000.0 + i * 50,
        })
    return pd.DataFrame(rows)


def test_parquet_round_trip_and_timezone_preservation(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df = make_sample_df(count=10, tz=timezone.utc)

    res = store.write_candles_atomic(
        df=df,
        instrument_id="NSE:INFY",
        exchange=Exchange.NSE,
        timeframe=Timeframe.M5,
    )
    assert res["status"] == "success"
    assert res["total_records"] == 10

    # Load back with Asia/Kolkata presentation
    loaded = store.load_candles(
        instrument_id="NSE:INFY",
        timeframe=Timeframe.M5,
        exchange=Exchange.NSE,
        tz_presentation=DEFAULT_TIMEZONE,
    )
    assert len(loaded) == 10
    assert str(loaded["timestamp"].dt.tz) == DEFAULT_TIMEZONE
    assert loaded["open"].iloc[0] == 100.0
    assert loaded["close"].iloc[-1] == 110.0


def test_rejection_of_naive_timestamps_at_storage_boundary(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df_naive = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15), "open": 100, "high": 105, "low": 95, "close": 102, "volume": 100}
    ])
    with pytest.raises(ValueError) as exc:
        store.write_candles_atomic(
            df=df_naive,
            instrument_id="NSE:RELIANCE",
            exchange=Exchange.NSE,
            timeframe=Timeframe.M5,
        )
    assert "Ambiguous naive timestamp" in str(exc.value)


def test_rejection_of_non_finite_prices(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df_inf = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": np.nan, "high": 105, "low": 95, "close": 102, "volume": 100}
    ])
    with pytest.raises(ValueError):
        store.write_candles_atomic(
            df=df_inf,
            instrument_id="NSE:RELIANCE",
            exchange=Exchange.NSE,
            timeframe=Timeframe.M5,
        )


def test_idempotent_repeated_imports(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df = make_sample_df(count=10, tz=timezone.utc)

    # First write
    res1 = store.write_candles_atomic(df, "NSE:HDFCBANK", Exchange.NSE, Timeframe.M5)
    assert res1["total_records"] == 10

    # Repeat exact write
    res2 = store.write_candles_atomic(df, "NSE:HDFCBANK", Exchange.NSE, Timeframe.M5)
    assert res2["total_records"] == 10  # Must NOT grow!
    assert res2["exact_duplicates"] == 10


def test_conflicting_duplicate_detection(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df_orig = make_sample_df(count=5, base_price=100.0, tz=timezone.utc)
    store.write_candles_atomic(df_orig, "NSE:SBIN", Exchange.NSE, Timeframe.M5)

    # Overlapping conflicting records (same timestamp, differing price)
    df_conflict = make_sample_df(count=5, base_price=150.0, tz=timezone.utc)

    # Without allow_correction: conflicts are detected, original kept
    res = store.write_candles_atomic(df_conflict, "NSE:SBIN", Exchange.NSE, Timeframe.M5, allow_correction=False)
    assert res["conflicts"] == 5
    loaded = store.load_candles("NSE:SBIN", Timeframe.M5, Exchange.NSE)
    assert loaded["open"].iloc[0] == 100.0  # Kept first

    # With allow_correction: verified correction updates values
    res_corr = store.write_candles_atomic(df_conflict, "NSE:SBIN", Exchange.NSE, Timeframe.M5, allow_correction=True)
    loaded_corr = store.load_candles("NSE:SBIN", Timeframe.M5, Exchange.NSE)
    assert loaded_corr["open"].iloc[0] == 150.0  # Updated


def test_date_range_predicate_filtering(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df = make_sample_df(count=20, tz=timezone.utc)
    store.write_candles_atomic(df, "NSE:NIFTY50", Exchange.NSE, Timeframe.M5)

    start_filter = datetime(2026, 10, 26, 9, 30, tzinfo=timezone.utc)
    end_filter = datetime(2026, 10, 26, 10, 0, tzinfo=timezone.utc)

    filtered = store.load_candles(
        "NSE:NIFTY50",
        Timeframe.M5,
        Exchange.NSE,
        start_dt=start_filter,
        end_dt=end_filter,
    )
    assert not filtered.empty
    assert len(filtered) < 20
    # Every row within bounds
    assert (filtered["timestamp"].dt.tz_convert("UTC") >= start_filter).all()
    assert (filtered["timestamp"].dt.tz_convert("UTC") <= end_filter).all()


def test_incremental_updates(tmp_path):
    store = ParquetCandleStore(root_dir=tmp_path / "parquet_store")
    df_day1 = make_sample_df(start_hour=9, count=5, tz=timezone.utc)
    df_day2 = make_sample_df(start_hour=11, count=5, tz=timezone.utc)

    store.write_candles_atomic(df_day1, "NSE:WIPRO", Exchange.NSE, Timeframe.M5)
    res2 = store.write_candles_atomic(df_day2, "NSE:WIPRO", Exchange.NSE, Timeframe.M5)
    assert res2["total_records"] == 10


def test_dataset_manifest_and_repository_end_to_end(tmp_path):
    reg = InstrumentRegistry(tmp_path / "test.db")
    store = ParquetCandleStore(tmp_path / "parquet")
    manifests = ManifestManager(tmp_path / "manifests", tmp_path / "test.db")
    repo = MarketDataRepository(registry=reg, candle_store=store, manifest_manager=manifests)

    sample_csv = SAMPLES_DIR / "sample_nifty50_daily.csv"
    manifest = repo.import_csv_dataset(
        file_path_or_buffer=sample_csv,
        symbol="NIFTY50",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.INDEX,
        is_synthetic=True,
    )
    assert manifest.record_count == 120
    assert manifest.is_synthetic is True
    assert len(manifest.checksum_sha256) == 64

    # Verify manifest query
    all_man = repo.list_datasets()
    assert len(all_man) == 1
    assert all_man[0].symbol == "NIFTY50"

    # Verify load through repository
    candles = repo.get_candles("NSE:NIFTY50", Timeframe.D1, Exchange.NSE)
    assert len(candles) == 120
    assert "timestamp" in candles.columns
