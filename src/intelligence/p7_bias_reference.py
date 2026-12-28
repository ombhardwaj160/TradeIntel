"""Versioned benchmark provenance validation for future feature snapshots."""

from hashlib import file_digest
from datetime import timedelta
from pathlib import Path
import time

import numpy as np
import pandas as pd


BENCHMARK_PROOF_VERSION = "benchmark-proof-v1"
MARKET_COLUMNS = ("market_ret1", "market_ret5", "market_ret20", "market_vol20")
REGIME_COLUMNS = ("hmm_risk_off", "hmm_risk_on", "hmm_high_vol")


def _aware(value, field):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return stamp


def verify_benchmark(
    features, *, expected_sessions, version, observed_at, path, sha256, decision_time,
    official_closes, require_full_reconciliation=False, regime_builder=None,
):
    """Check one immutable Nifty 50 data vintage against all feature rows.

    Supply the latest 21 actual NSE session dates in ascending order from the
    same trusted exchange calendar as the prediction cutoff. Official closes
    must come from independently verified, cutoff-admitted reports. The result
    certifies HMM inputs only when a causal same-source regime builder is supplied.
    """
    cutoff = _aware(decision_time, "decision_time")
    observed = _aware(observed_at, "observed_at")
    if not version or observed > cutoff:
        raise ValueError("Benchmark source version was unavailable at the decision cutoff")
    wanted = [pd.Timestamp(value).date() for value in expected_sessions]
    if len(wanted) != 21 or wanted != sorted(set(wanted)):
        raise ValueError("Exactly 21 unique, ordered exchange sessions are required")
    if features.empty:
        raise ValueError("Feature frame is empty")
    origins = [_aware(value, "origin_time") for value in features.origin_time.unique()]
    if len(origins) != 1 or origins[0] > cutoff or origins[0].tz_convert("Asia/Kolkata").date() != wanted[-1]:
        raise ValueError("Feature origin does not match the benchmark window and decision cutoff")
    with path.open("rb") as source:
        actual_sha = file_digest(source, "sha256").hexdigest()
        if actual_sha != sha256:
            raise ValueError("Benchmark source hash mismatch")
        source.seek(0)
        bars = pd.read_parquet(source, columns=["timestamp", "close"])
    dates = pd.to_datetime(bars.timestamp, utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    bars.index = dates
    if len(bars) == 0 or not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Benchmark data has duplicate or unordered sessions")
    prefix = bars.loc[bars.index <= wanted[-1], "close"]
    if prefix.tail(21).index.tolist() != wanted or bars.index[-1] != wanted[-1]:
        raise ValueError("Benchmark window has missing, unexpected or future sessions")
    closes = prefix.tail(21).to_numpy(dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Benchmark source contains invalid closes")
    missing_official = []
    for date, close in zip(wanted, closes, strict=True):
        expected = official_closes.get(date)
        if expected is None:
            missing_official.append(date.isoformat())
        elif not np.isfinite(expected) or abs(close - expected) > .00500001:
            raise ValueError(f"Archived benchmark close differs from official NSE close on {date}")
    if wanted[-1].isoformat() in missing_official or (require_full_reconciliation and missing_official):
        raise ValueError("Required independent benchmark closes are unavailable")
    values = {
        f"market_ret{n}": float((closes[-1] / closes[-1 - n] - 1) * 100)
        for n in (1, 5, 20)
    }
    values["market_vol20"] = float(np.std(closes[1:] / closes[:-1] - 1, ddof=1) * 100)
    for field in MARKET_COLUMNS:
        if field not in features or not np.allclose(features[field], values[field], atol=1e-5, rtol=0):
            raise ValueError(f"Signed feature {field} differs from the pinned benchmark vintage")
    proof = {
        "proof_version": BENCHMARK_PROOF_VERSION,
        "benchmark": "NSE:NIFTY50",
        "benchmark_version": version,
        "benchmark_sha256": actual_sha,
        "source_observed_at": observed.isoformat(),
        "decision_cutoff": cutoff.isoformat(),
        "origin": origins[0].isoformat(),
        "feature_rows": len(features),
        "feature_values": values,
        "window_sessions": [date.isoformat() for date in wanted],
        "independent_closes_matched": len(wanted) - len(missing_official),
        "missing_independent_closes": missing_official,
        "full_window_reconciled": not missing_official,
        "hmm_inputs_recomputed": False,
    }
    if regime_builder is not None:
        raw = bars.reset_index(drop=True)
        regimes = regime_builder(raw)
        if len(regimes) != len(raw):
            raise ValueError("Unexpected length for the same-source HMM history")
        expected = regimes.iloc[-1].loc[list(REGIME_COLUMNS)].to_numpy(dtype=float)
        if not np.isfinite(expected).all() or not np.isclose(expected.sum(), 1.0, atol=1e-6):
            raise ValueError("Verified benchmark vintage has no valid HMM posterior")
        for field, value in zip(REGIME_COLUMNS, expected, strict=True):
            if field not in features or not np.allclose(features[field], value, atol=1e-5, rtol=0):
                raise ValueError(f"Signed feature {field} differs from the pinned benchmark vintage")
        proof["hmm_inputs_recomputed"] = True
        proof["hmm_inputs"] = dict(zip(REGIME_COLUMNS, map(float, expected), strict=True))
    return proof


def benchmark_sessions(calendar, session):
    """Return 21 real exchange dates, including supported special sessions."""
    days = []
    cursor = pd.Timestamp(session).date()
    if not calendar.session(cursor):
        raise ValueError("Benchmark origin is not an exchange session")
    while len(days) < 21:
        if calendar.session(cursor):
            days.append(cursor)
        cursor -= timedelta(days=1)
    return list(reversed(days))


def prove_current_benchmark(runtime, calendar, session, features, version, *, now, deadline):
    """Admit only official-close evidence observed by now, and recompute HMM once."""
    from src.intelligence.labels import close_times
    from src.intelligence.regimes import market_regimes
    from src.intelligence.reliability import official_index_source

    if not version or version.get("instrument") != "NSE:NIFTY50" or version.get("timeframe") != "1d":
        raise ValueError("Same-source daily NIFTY50 reference metadata is unavailable")
    cutoff = _aware(now, "now")
    days = benchmark_sessions(calendar, session)
    closes, official_pins = {}, {}
    for day in [days[-1], *days[:-1]]:
        if time.monotonic() >= deadline:
            raise TimeoutError("Benchmark proof exceeded the direction deadline")
        try:
            official = official_index_source(runtime, day, allow_download=(day == days[-1]))
        except ValueError as error:
            if day == days[-1] or str(error) != "Independent official index report unavailable":
                raise
            continue
        record = official["record"]
        if _aware(record["first_observed_at"], "official observation") > cutoff:
            # The origin report may have been archived by the request above.
            if day != days[-1]:
                continue
            if _aware(record["first_observed_at"], "official observation") > pd.Timestamp.now(tz="UTC"):
                raise ValueError("Official origin report timestamp is in the future")
        cutoff = max(cutoff, _aware(record["first_observed_at"], "official observation"))
        closes[day] = official["close"]
        official_pins[day.isoformat()] = record["sha256"]

    def build_regimes(bars):
        frame = bars.assign(origin_time=close_times(bars, "1d"))
        regimes, _ = market_regimes(frame[["origin_time", "close"]])
        return regimes

    proof = verify_benchmark(
        features, expected_sessions=days, version=version["id"], observed_at=version["observed_at"],
        path=Path(version["path"]), sha256=version["sha256"], decision_time=cutoff,
        official_closes=closes, regime_builder=build_regimes,
    )
    if time.monotonic() >= deadline:
        raise TimeoutError("Benchmark proof exceeded the direction deadline")
    proof["official_index_sha256"] = official_pins
    return proof
