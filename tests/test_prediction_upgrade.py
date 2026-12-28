import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from src.analysis.stock_outlook import build_outlook, entry_readiness, _analog_prediction, skill_module, chart_patterns, rounded_probabilities
from src.analysis.trader_replay import completed_intraday, opening_range_signal, run_time_machine
from src.operations.calendar import IST


def daily(count=900):
    rng = np.random.default_rng(732)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, count)))
    opens = np.r_[prices[0], prices[:-1]]
    return pd.DataFrame({"timestamp": pd.date_range("2022-01-03", periods=count, freq="B", tz=IST),
        "open": opens, "high": np.maximum(opens, prices) * 1.004,
        "low": np.minimum(opens, prices) * 0.996, "close": prices,
        "volume": rng.integers(50000, 150000, count)})


def intraday():
    today = datetime(2026, 11, 26, 10, 10, tzinfo=IST)
    days = pd.bdate_range(end="2026-11-25", periods=22)
    rows = []
    for index, day in enumerate([*days, pd.Timestamp("2026-11-26")]):
        current = index == len(days)
        for bar in range(11 if current else 75):
            stamp = datetime.combine(day.date(), datetime.min.time(), tzinfo=IST) + timedelta(hours=9, minutes=15 + 5 * bar)
            price = 100 + 0.01 * bar
            row = dict(timestamp=stamp, open=price, high=price + 0.1, low=price - 0.1, close=price, volume=1000)
            if current and bar < 3:
                row.update(open=100, high=100.5, low=99.5, close=100)
            elif current and bar == 3:
                row.update(open=100, high=101.2, low=100, close=101)
            elif current and bar == 4:
                row.update(open=101, high=101.2, low=99, close=100.2)
            rows.append(row)
    return pd.DataFrame(rows), today


def test_forecast_numbers_are_finite_and_probabilities_are_coherent():
    result = build_outlook(daily(), verified=True)
    assert result["available"]
    assert sum(result["probabilities"]) == pytest.approx(1)
    assert all(0 <= probability <= 1 for probability in result["probabilities"])
    assert result["low_pct"] <= result["estimate_pct"] <= result["high_pct"]
    assert result["estimated_price"] == pytest.approx(result["reference_price"] + result["expected_change_rupees"])
    assert len(result["indices"]) >= 20
    assert min(abs(a - b) for i, a in enumerate(result["indices"]) for b in result["indices"][i + 1:]) >= 5
    assert result["validation"]["samples"] >= 30


def test_displayed_probabilities_total_one_hundred():
    assert sum(rounded_probabilities([0.324, 0.634, 0.042])) == 100
    assert sum(rounded_probabilities([1 / 3] * 3)) == 100


def test_a_past_decision_cannot_see_future_labels_or_scaling():
    rng = np.random.default_rng(111)
    features = rng.normal(size=(800, 8))
    target = rng.normal(size=800)
    first = _analog_prediction(features, target, 600, 5)
    features[601:] = 1e6
    target[596:] = -1e6
    second = _analog_prediction(features, target, 600, 5)
    assert first == second


def test_as_of_removes_future_prices_and_patterns():
    frame = daily(1000)
    session = frame.iloc[899].timestamp.date()
    expected = build_outlook(frame.iloc[:900], as_of=session, verified=True)
    frame.loc[900:, ["open", "high", "low", "close"]] *= 5
    assert build_outlook(frame, as_of=session, verified=True) == expected


def test_missing_unverified_and_stale_data_never_suggest_an_entry():
    assert not build_outlook(daily(19), verified=True)["available"]
    assert not build_outlook(daily(), verified=False)["available"]
    result = build_outlook(daily(), as_of=datetime(2026, 11, 26).date(), verified=True)
    assert entry_readiness(result)[0] == "REFRESH DATA"
    result.update(stale=False, validated=False)
    assert entry_readiness(result)[0] == "WAIT — NO PROVEN EDGE"


def test_named_breakout_pattern_uses_only_prior_closes():
    frame = daily(60)
    frame.loc[59, "close"] = frame.close.iloc[:59].max() * 1.05
    frame.loc[59, "high"] = frame.close.iloc[59] * 1.01
    assert "breakout_20d" in [item["rule"] for item in chart_patterns(frame)["matches"]]


def test_incomplete_and_missing_intraday_bars_cannot_confirm_a_trigger():
    frame, now = intraday()
    forming = frame.tail(1).copy()
    forming["timestamp"] = now - timedelta(minutes=1)
    assert completed_intraday(forming, now).empty
    missing = frame.drop(frame.index[-10])
    signal = opening_range_signal(missing, "TEST", now)
    assert signal["status"] == "no-data"
    assert "missing" in signal["reason"]


def test_skill_stop_wins_when_a_bar_hits_both_levels():
    tm = skill_module("trader-in-timemachine", "timemachine.py")
    pool = {index: [(1, 1.1, 0.9, 1)] for index in range(75)}
    first = tm.simulate(pool, 100, 99, 102, 3, 5, replays=100, seed=19)
    assert first == tm.simulate(pool, 100, 99, 102, 3, 5, replays=100, seed=19)
    assert first["p_stop"] == 1
    assert first["p_target"] == 0
    assert first["avg_R"] == -1


def test_time_machine_excludes_today_and_flags_already_settled_trade():
    frame, now = intraday()
    result = run_time_machine(frame, "M&M", now, source="orb", replays=100)
    assert result["mc"]["pool_sessions"] == 22
    assert result["mc"]["pool_to"] < now.date().isoformat()
    assert result["observed_outcome"].startswith("Stop was already touched")
    assert result["historical_entry"]
    assert result["mc"]["p_target"] + result["mc"]["p_stop"] + result["mc"]["p_neither"] == pytest.approx(1, abs=0.001)


def test_time_machine_requires_twenty_full_sessions_and_fresh_entry():
    frame, now = intraday()
    with pytest.raises(ValueError, match="at least 20"):
        run_time_machine(frame.tail(300), "20MICRONS", now, replays=50)
    with pytest.raises(ValueError, match="stale"):
        run_time_machine(frame, "TEST", now + timedelta(minutes=30), replays=50)
