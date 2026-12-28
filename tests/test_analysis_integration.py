"""
Integration tests for Technical Analysis Report and JSON serialization.
"""

from datetime import datetime, timezone
import json
import pytest

from src.analysis.report import generate_analysis_report, AnalysisReport
from src.data.instrument_registry import InstrumentRegistry
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.storage import ParquetCandleStore
from config.settings import SAMPLES_DIR


def test_analysis_report_generation_and_json_serialization(tmp_path):
    db_path = tmp_path / "test_journal.sqlite3"
    repo = MarketDataRepository(
        registry=InstrumentRegistry(db_path),
        candle_store=ParquetCandleStore(tmp_path / "processed"),
        manifest_manager=ManifestManager(tmp_path / "manifests", db_path),
    )
    # Load sample daily data
    sample_file = SAMPLES_DIR / "sample_nifty50_daily.csv"
    assert sample_file.exists()

    manifest = repo.import_csv_dataset(
        file_path_or_buffer=sample_file,
        symbol="NIFTY50",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.INDEX,
        is_synthetic=True,
    )

    df_candles = repo.get_candles("NSE:NIFTY50", Timeframe.D1, Exchange.NSE)
    assert not df_candles.empty

    report = generate_analysis_report(
        df=df_candles,
        instrument_id="NSE:NIFTY50",
        exchange="NSE",
        timeframe="1d",
        is_synthetic=True,
    )

    assert report.instrument_id == "NSE:NIFTY50"
    assert report.is_synthetic is True
    assert "close" in report.key_indicators
    assert report.trend.trend_state in ("BULLISH", "BEARISH", "SIDEWAYS", "MIXED")

    # Verify JSON serialization
    json_str = report.model_dump_json(indent=2)
    assert len(json_str) > 100
    parsed = json.loads(json_str)
    assert parsed["instrument_id"] == "NSE:NIFTY50"

    # Verify round-trip deserialization
    deserialized = AnalysisReport.model_validate_json(json_str)
    assert deserialized.instrument_id == report.instrument_id
    assert deserialized.trend.trend_state == report.trend.trend_state
