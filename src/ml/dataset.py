"""Dataset eligibility, filtering, and provenance validation for ML training."""

from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, date, timezone
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.quality import validate_market_data, DataQualityReport
from src.data.repository import MarketDataRepository
from src.data.manifest import DatasetManifest


class DatasetEligibilityReport(BaseModel):
    """Validation report ensuring a dataset meets strict ML training requirements."""
    model_config = ConfigDict(frozen=True)

    is_eligible: bool
    instrument_id: str
    symbol: str
    exchange: str
    timeframe: str
    record_count: int
    source_provider: str
    is_synthetic: bool
    quality_valid: bool
    reasons: List[str] = Field(default_factory=list)
    rejection_errors: List[str] = Field(default_factory=list)


def check_dataset_eligibility(
    df: pd.DataFrame,
    manifest: Optional[DatasetManifest] = None,
    min_required_bars: int = 100,
    allow_synthetic: bool = False,
    timeframe: Timeframe = Timeframe.D1,
) -> DatasetEligibilityReport:
    """Validate whether historical candle data is eligible for ML training without leakage or corruption.
    
    Rules:
    - Synthetic data is rejected by default unless explicitly allowed for testing.
    - Missing columns or non-chronological order are rejected.
    - Dataset must contain sufficient bars for walk-forward splits.
    - Quality audit must confirm zero high/low breaches and non-finite numbers.
    """
    rejection_errors: List[str] = []
    reasons: List[str] = []

    if df.empty:
        return DatasetEligibilityReport(
            is_eligible=False,
            instrument_id="UNKNOWN",
            symbol="UNKNOWN",
            exchange="UNKNOWN",
            timeframe=timeframe.value,
            record_count=0,
            source_provider="UNKNOWN",
            is_synthetic=False,
            quality_valid=False,
            rejection_errors=["Empty dataset provided."],
        )

    # 1. Check synthetic flag
    is_synth = manifest.is_synthetic if manifest else False
    if "is_synthetic" in df.columns:
        is_synth = bool(df["is_synthetic"].iloc[0])

    if is_synth and not allow_synthetic:
        rejection_errors.append(
            "Synthetic data rejected: Models cannot be trained on synthetic fixtures for real market analysis."
        )

    # 2. Check bar count
    rec_count = len(df)
    if rec_count < min_required_bars:
        rejection_errors.append(
            f"Insufficient observations: Dataset has {rec_count} bars; minimum required is {min_required_bars}."
        )

    # 3. Check chronological ordering
    if "timestamp" in df.columns:
        is_monotonic = df["timestamp"].is_monotonic_increasing
        if not is_monotonic:
            rejection_errors.append("Dataset timestamps are not in strict monotonic chronological order.")

    # 4. Data Quality Gating
    q_rep = validate_market_data(df, timeframe=timeframe, strict=True, is_synthetic=is_synth)
    if not q_rep.is_valid:
        rejection_errors.extend([f"Quality defect: {e}" for e in q_rep.errors])

    inst_id = str(df["instrument_id"].iloc[0]) if "instrument_id" in df.columns else (manifest.instrument_id if manifest else "UNKNOWN")
    sym = str(df["symbol"].iloc[0]) if "symbol" in df.columns else (manifest.symbol if manifest else "UNKNOWN")
    exch = str(df["exchange"].iloc[0]) if "exchange" in df.columns else (manifest.exchange if manifest else "UNKNOWN")
    src = str(df["source_provider"].iloc[0]) if "source_provider" in df.columns else (manifest.source_provider if manifest else "UNKNOWN")

    is_eligible = len(rejection_errors) == 0
    if is_eligible:
        reasons.append(f"Passed all {rec_count} bars quality, chronological, and provenance checks.")

    return DatasetEligibilityReport(
        is_eligible=is_eligible,
        instrument_id=inst_id,
        symbol=sym,
        exchange=exch,
        timeframe=timeframe.value,
        record_count=rec_count,
        source_provider=src,
        is_synthetic=is_synth,
        quality_valid=q_rep.is_valid,
        reasons=reasons,
        rejection_errors=rejection_errors,
    )
