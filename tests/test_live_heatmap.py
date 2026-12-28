from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from src.analysis.live_market import quote_from_candles, breadth, filter_catalog, build_intraday_outlook
from src.data.live_quotes import fetch_quote_batch
from src.dashboard.pages.heatmap import heatmap_html
from src.operations.calendar import IST


def quote_bars():
    return pd.DataFrame([
        dict(timestamp=datetime(2026, 11, 25, 15, 25, tzinfo=IST), open=100, high=101, low=99, close=100, volume=1000),
        dict(timestamp=datetime(2026, 11, 26, 14, 0, tzinfo=IST), open=100, high=102, low=99, close=101, volume=1100),
        dict(timestamp=datetime(2026, 11, 26, 14, 5, tzinfo=IST), open=101, high=103, low=100, close=102, volume=1200),
        dict(timestamp=datetime(2026, 11, 26, 14, 10, tzinfo=IST), open=102, high=110, low=101, close=109, volume=900),
    ])


def intraday_bars():
    days = list(pd.bdate_range(end="2026-11-25", periods=28)) + [pd.Timestamp("2026-11-26")]
    rng = np.random.default_rng(371)
    rows, price = [], 1000.0
    for day in days:
        for index in range(12 if day.date() == datetime(2026, 11, 26).date() else 75):
            stamp = datetime.combine(day.date(), datetime.min.time(), tzinfo=IST) + timedelta(hours=9, minutes=15 + 5 * index)
            opening = price
            price *= np.exp(rng.normal(0, 0.0008))
            rows.append(dict(timestamp=stamp, open=opening, high=max(opening, price) * 1.0003,
                             low=min(opening, price) * 0.9997, close=price, volume=int(rng.integers(1000, 10000))))
    return pd.DataFrame(rows)


def test_live_quote_excludes_forming_bar_and_has_comparable_previous_close():
    result = quote_from_candles(quote_bars(), "TEST", datetime(2026, 11, 26, 14, 12, tzinfo=IST))
    assert result["price"] == 102
    assert result["change_pct"] == pytest.approx(2)
    assert result["current"]


def test_stale_and_missing_quotes_do_not_inflate_market_breadth():
    now = datetime(2026, 11, 26, 14, 40, tzinfo=IST)
    stale = quote_from_candles(quote_bars(), "TEST", now)
    missing = quote_from_candles(pd.DataFrame(), "MISSING", now)
    result = breadth([stale, missing])
    assert result == dict(coverage=2, comparable=0, advances=0, declines=0, flat=0, missing=1, stale=1)


def test_unavailable_prior_close_is_never_filled_with_zero_change():
    result = quote_from_candles(quote_bars().iloc[1:], "TEST", datetime(2026, 11, 26, 14, 12, tzinfo=IST))
    assert result["change_pct"] is None
    assert "missing" in result["reason"]


def test_catalog_search_reaches_well_beyond_first_fifty():
    catalog = [dict(symbol=f"STOCK{index:04}", name=f"Company {index}", sector="Tech", is_fno=index % 2 == 0) for index in range(1200)]
    assert filter_catalog(catalog, "STOCK0912")[0]["symbol"] == "STOCK0912"
    assert len(filter_catalog(catalog, fno_only=True)) == 600
    assert len(filter_catalog(catalog)) == 1200


def test_partial_batch_preserves_the_missing_symbol_and_its_identity():
    now = datetime(2026, 11, 26, 14, 12, tzinfo=IST)
    frame = quote_bars().set_index("timestamp").rename(columns=str.title)
    raw = pd.concat({"ONE.NS": frame}, axis=1)
    results = fetch_quote_batch(("ONE", "TWO"), now, downloader=lambda *a, **kw: raw)
    assert results[0]["price"] == 102
    assert results[1]["symbol"] == "TWO" and results[1]["price"] is None
    unlabelled = fetch_quote_batch(("ONE", "TWO"), now, downloader=lambda *a, **kw: frame)
    assert all(result["price"] is None for result in unlabelled)


def test_heatmap_escapes_metadata_and_encodes_nse_symbols():
    item = dict(symbol="M&M", name='<script>alert("x")</script>', sector="Auto")
    rows = {"M&M": dict(price=102, change_pct=1, current=True, timestamp=None, status="Recent")}
    result = heatmap_html([item], rows, {})
    assert "stock=NSE%3AM%26M" in result
    assert "<script>" not in result
    assert "M&amp;M" in result


def test_fresh_price_never_disguises_an_old_daily_forecast():
    item = dict(symbol="TEST", name="Test stock", sector="Tech")
    quotes = {"TEST": dict(price=102, change_pct=1, current=True, timestamp=None, status="Recent")}
    old = {"TEST": dict(available=True, stale=True, estimate_pct=12.34, probabilities=[0.7, 0.2, 0.1])}
    rendered = heatmap_html([item], quotes, old)
    assert "Daily history stale" in rendered and "+12.34%" not in rendered
    forecast_view = heatmap_html([item], quotes, old, forecast_mode=True)
    assert "Awaiting data" in forecast_view and "Stale daily history" in forecast_view


def test_intraday_forecast_is_finite_and_its_test_labels_stay_within_session():
    now = datetime(2026, 11, 26, 10, 15, tzinfo=IST)
    result = build_intraday_outlook(intraday_bars(), now, 3, verified=True)
    assert result["available"], result["reason"]
    assert sum(result["probabilities"]) == pytest.approx(1)
    assert result["low_pct"] <= result["estimate_pct"] <= result["high_pct"]
    assert pd.Timestamp(result["endpoint"]) == datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    for test in result["validation_predictions"]:
        endpoint = pd.Timestamp(test["date"]) + timedelta(minutes=20)
        assert endpoint.hour * 60 + endpoint.minute <= 910


def test_future_intraday_prices_do_not_change_a_past_forecast():
    now = datetime(2026, 11, 26, 10, 5, tzinfo=IST)
    frame = intraday_bars()
    first = build_intraday_outlook(frame, now, 3, verified=True)
    forming = frame.timestamp + timedelta(minutes=5) > now
    frame.loc[forming, ["open", "high", "low", "close"]] *= 10
    assert first == build_intraday_outlook(frame, now, 3, verified=True)


def test_intraday_forecast_refuses_stale_unverified_missing_or_late_data():
    frame = intraday_bars()
    now = datetime(2026, 11, 26, 10, 15, tzinfo=IST)
    assert not build_intraday_outlook(frame, now, 3, verified=False)["available"]
    assert "stale" in build_intraday_outlook(frame, now + timedelta(minutes=30), 3, verified=True)["reason"]
    missing = frame.drop(frame.index[-5])
    assert "missing" in build_intraday_outlook(missing, now, 3, verified=True)["reason"]
