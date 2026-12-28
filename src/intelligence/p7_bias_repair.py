"""Append sourced missing Nifty sessions in a dedicated direction-research archive."""

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd


SPECIAL_SESSION = "2026-11-08"
SPECIAL_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_08112026.csv"
SOURCE_SHA256 = "6c9a4ff82fc00d57740d4fd53417c3e30e79be78719efd9c737bfc68ab78f940"
INDEX = "NSE:NIFTY50"
REQUIRED = ("timestamp", "open", "high", "low", "close", "volume")
ARCHIVE_SCOPE = "phase6-benchmark-v1"


def parse_special(payload):
    if sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("Official NSE special-session payload hash mismatch")
    frame = pd.read_csv(BytesIO(payload))
    rows = frame[frame["Index Name"].str.strip().str.upper().eq("NIFTY 50")]
    if len(rows) != 1:
        raise ValueError("Official special-session Nifty 50 report has no unique matching row")
    row = rows.iloc[0]
    session = pd.to_datetime(row["Index Date"], format="%d-%m-%Y")
    if session.date().isoformat() != SPECIAL_SESSION:
        raise ValueError("Official source selected the wrong special session")
    return {
        "timestamp": session.tz_localize("Asia/Kolkata").tz_convert("UTC"),
        "open": float(row["Open Index Value"]),
        "high": float(row["High Index Value"]),
        "low": float(row["Low Index Value"]),
        "close": float(row["Closing Index Value"]),
        "volume": float(row["Volume"]),
    }


def add_verified_session(market, bar):
    """Insert a missing exchange date while preserving all existing UTC/OHLCV values."""
    source = market.loc[:, REQUIRED].copy()
    dates = source.timestamp.dt.tz_convert("Asia/Kolkata").dt.date
    session = bar["timestamp"].tz_convert("Asia/Kolkata").date()
    same_day = source.loc[dates.eq(session)]
    if len(same_day):
        if len(same_day) != 1 or abs(float(same_day.close.iloc[0]) - bar["close"]) > .00500001:
            raise ValueError("Provider special-session candle conflicts with the official close")
        return source, False
    if not (dates.min() < session < dates.max()):
        raise ValueError("Official session is not inside the observed provider prefix")
    combined = pd.concat([source, pd.DataFrame([bar])], ignore_index=True)
    combined = combined.sort_values("timestamp", kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        combined.loc[~combined.timestamp.eq(bar["timestamp"])].reset_index(drop=True),
        source.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    return combined, True


def reference_archive(runtime):
    from src.intelligence.data import MarketArchive
    from src.intelligence.paths import ResearchPaths

    return MarketArchive(ResearchPaths(Path(runtime) / "phase6/benchmark-archive"))


def special_evidence(runtime, cutoff):
    directory = Path(runtime) / "phase6/benchmark-sources"
    marker = directory / (SPECIAL_SESSION + ".json")
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    observed = pd.Timestamp(record["first_observed_at"])
    if observed.tzinfo is None or observed > pd.Timestamp(cutoff):
        raise ValueError("Official special-session archive proof is unavailable at this cutoff")
    if record["sha256"] != SOURCE_SHA256 or record["source"] != SPECIAL_URL:
        raise ValueError("Official special-session archive proof is inconsistent")
    payload = (directory / (SOURCE_SHA256 + ".csv")).read_bytes()
    return parse_special(payload), record


def register_special_evidence(runtime, payload, now):
    """Register immutable evidence while the caller holds the runtime ResearchLock."""
    parse_special(payload)
    directory = Path(runtime) / "phase6/benchmark-sources"
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / (SOURCE_SHA256 + ".csv")
    marker = directory / (SPECIAL_SESSION + ".json")
    if not raw.exists():
        with raw.open("xb") as output:
            output.write(payload)
    if not marker.exists():
        with marker.open("x", encoding="utf-8") as output:
            json.dump({"source": SPECIAL_URL, "sha256": SOURCE_SHA256,
                       "first_observed_at": pd.Timestamp(now).isoformat()}, output, allow_nan=False)
    return special_evidence(runtime, now)


def prepare_direction_reference(runtime, archive, session, *, now=None):
    """Reapply the official calendar bar to any new provider vintage before research scoring."""
    now = now or datetime.now(timezone.utc)
    market, provider = archive.load(INDEX, known_at=now)
    if provider is None:
        raise ValueError("Daily NIFTY50 source version is unavailable")
    if str(session) <= SPECIAL_SESSION:
        return market, provider, "market-archive"
    evidence = special_evidence(runtime, now)
    if evidence is None:
        return market, provider, "market-archive"
    bar, record = evidence
    combined, inserted = add_verified_session(market, bar)
    if not inserted:
        return market, provider, "market-archive"
    scoped = reference_archive(runtime)
    version = scoped.commit(
        combined, INDEX, "1d", "TradeIntel-NSE-reconciliation", SPECIAL_URL,
        price_basis=provider["price_basis"],
        metadata={
            "benchmark_scope": ARCHIVE_SCOPE, "provider_version": provider["id"],
            "provider_sha256": provider["sha256"], "added_session": SPECIAL_SESSION,
            "official_index_sha256": record["sha256"], "official_index_source": record["source"],
            "official_archive_observed_at": record["first_observed_at"],
            "provider_rows_preserved": len(market),
        },
    )
    return combined, version, ARCHIVE_SCOPE
