from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/intelligence"))
from p7_bias_reference import verify_benchmark


@pytest.fixture
def benchmark(tmp_path):
    sessions = pd.bdate_range("2026-10-01", periods=21, tz="Asia/Kolkata")
    closes = 100 + np.arange(21) + np.sin(np.arange(21))
    path = tmp_path / "reference.parquet"
    pd.DataFrame({"timestamp": sessions, "close": closes}).to_parquet(path)
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    origin = sessions[-1] + pd.Timedelta(hours=16)
    observed = origin + pd.Timedelta(minutes=20)
    frame = pd.DataFrame({
        "origin_time": [origin, origin],
        **{f"market_ret{n}": [(closes[-1] / closes[-1-n] - 1) * 100] * 2 for n in (1, 5, 20)},
        "market_vol20": [pd.Series(closes).pct_change().std() * 100] * 2,
    })
    arguments = {
        "expected_sessions": list(sessions.date), "path": path, "sha256": digest,
        "version": "archived-source-id", "observed_at": observed,
        "decision_time": observed + pd.Timedelta(minutes=10),
        "official_closes": dict(zip(sessions.date, closes, strict=True)),
    }
    return frame, arguments


def test_recomputes_signed_features_from_the_pinned_source(benchmark):
    frame, arguments = benchmark
    proof = verify_benchmark(frame, **arguments, require_full_reconciliation=True)
    assert proof["benchmark_sha256"] == arguments["sha256"]
    assert proof["feature_rows"] == 2
    assert proof["independent_closes_matched"] == 21
    assert proof["full_window_reconciled"] is True
    assert proof["feature_values"]["market_ret5"] == pytest.approx(frame.market_ret5.iloc[0])


def test_rejects_stale_or_mixed_feature_rows_even_when_official_origin_matches(benchmark):
    frame, arguments = benchmark
    frame.loc[1, "market_ret20"] += 1
    with pytest.raises(ValueError, match="market_ret20 differs"):
        verify_benchmark(frame, **arguments)


def test_distinguishes_partial_reconciliation_from_required_full_window(benchmark):
    frame, arguments = benchmark
    unconfirmed = arguments["expected_sessions"][0]
    arguments["official_closes"].pop(unconfirmed)
    proof = verify_benchmark(frame, **arguments)
    assert proof["missing_independent_closes"] == [unconfirmed.isoformat()]
    assert not proof["full_window_reconciled"]
    with pytest.raises(ValueError, match="official|independent"):
        verify_benchmark(frame, **arguments, require_full_reconciliation=True)
    arguments["official_closes"].pop(arguments["expected_sessions"][-1])
    with pytest.raises(ValueError, match="independent"):
        verify_benchmark(frame, **arguments)


def test_rejects_a_conflicting_historical_official_close(benchmark):
    frame, arguments = benchmark
    arguments["official_closes"][arguments["expected_sessions"][0]] += 10
    with pytest.raises(ValueError, match="differs from official NSE close"):
        verify_benchmark(frame, **arguments)


def test_rejects_inconsistent_date_and_source_hash(benchmark):
    frame, arguments = benchmark
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_benchmark(frame, **{**arguments, "sha256": "wrong"})
    with pytest.raises(ValueError, match="unavailable"):
        verify_benchmark(frame, **{**arguments, "observed_at": arguments["decision_time"] + pd.Timedelta(minutes=1)})
    with pytest.raises(ValueError, match="timezone-aware"):
        verify_benchmark(frame, **{**arguments, "decision_time": "2026-12-01"})
    invalid = arguments["expected_sessions"].copy()
    invalid[0] -= pd.Timedelta(days=3)
    with pytest.raises(ValueError, match="missing, unexpected or future"):
        verify_benchmark(frame, **{**arguments, "expected_sessions": invalid})
