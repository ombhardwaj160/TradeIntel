"""Separate intraday snapshots from premarket and daily research."""

from datetime import date, datetime, time, timedelta, timezone
import math
import statistics

import pandas as pd

from .p7_information import IST, archive_frame, inventory, number, timestamp

BAR = timedelta(minutes=5)


def calculate(frame, session, cutoff, previous_close=None):
    """Research features from closed 5m bar-start-labelled observations."""
    session = date.fromisoformat(str(session))
    cutoff = timestamp(cutoff)
    opening = datetime.combine(session, time(9, 15), IST)
    closing = datetime.combine(session, time(15, 30), IST)
    first_signal = opening + 6 * BAR
    if not first_signal <= cutoff < closing:
        return dict(status="outside_opening_range_signal_window", entry_at=None)
    stamp = pd.to_datetime(frame["timestamp"], utc=True)
    valid = frame.loc[stamp.ge(opening) & stamp.lt(closing) & (stamp + BAR).le(cutoff)].assign(
        timestamp=stamp).sort_values("timestamp").set_index("timestamp")
    expected = pd.date_range(opening, periods=(cutoff - opening) // BAR, freq=BAR).tz_convert("UTC")
    if not valid.index.equals(expected):
        return dict(status="missing_stale_or_duplicate_bars", entry_at=None)
    opening_range = valid.iloc[:6]
    high, low = number(opening_range.high.max()), number(opening_range.low.min())
    last, first = number(valid.close.iloc[-1]), number(valid.open.iloc[0])
    volume = number(valid.volume.sum())
    if high is None or low is None or not first or first < 0 or not last or last < 0:
        return dict(status="invalid_prices", entry_at=None)
    if not volume or volume < 0:
        return dict(status="unavailable_volume", entry_at=None)
    full = frame.assign(timestamp=stamp).sort_values("timestamp")
    earlier = full.loc[full.timestamp.lt(opening)].copy()
    earlier["local"] = earlier.timestamp.dt.tz_convert(IST)
    earlier["date"] = earlier.local.dt.date
    earlier["clock"] = earlier.local.dt.time
    clock = valid.index[-1].tz_convert(IST).time()
    matched = earlier.loc[earlier.clock.between(time(9, 15), clock)]
    baseline = [float(day.volume.sum()) for _, day in matched.groupby("date", sort=True)
                if list(day.clock) == list(expected.tz_convert(IST).time)][-20:]
    baseline = statistics.median(baseline) if len(baseline) >= 5 else None
    previous_close = number(previous_close)
    gap = first / previous_close - 1 if previous_close and previous_close > 0 else None
    move = last / first - 1
    relative = volume / baseline if baseline and baseline > 0 else None
    typical = (valid.high + valid.low + valid.close) / 3
    proposed_entry = opening + ((cutoff - opening) // BAR + 1) * BAR
    return dict(status="available" if proposed_entry < closing else "no_executable_bar_remaining",
                info_cutoff=cutoff.isoformat(), prediction_at=None,
                entry_at=proposed_entry.isoformat() if proposed_entry < closing else None,
                opening_range_high=high, opening_range_low=low,
                opening_momentum=number(opening_range.close.iloc[-1] / first - 1),
                vwap_bar_proxy=number((typical * valid.volume).sum() / volume),
                relative_intraday_volume=relative, cumulative_volume=volume,
                liquidity_turnover_proxy=number((typical * valid.volume).sum()),
                historical_comparable_volume=baseline, gap=gap,
                gap_continuation=(gap * move > 0) if gap else None,
                gap_reversal=(gap * move < 0) if gap else None,
                breakout="above" if last > high else "below" if last < low else "within",
                breakout_volume_confirmed=(last > high or last < low) and relative >= 1.5 if relative is not None else None,
                volatility_5m=number(valid.close.pct_change(fill_method=None).std()),
                elapsed_minutes=(cutoff - opening).total_seconds() / 60, research_only=True)


def collect_intraday(runtime_path, instrument, session, *, cutoff, previous_close=None):
    """Read-only adapter for the existing prospective MarketArchive 5m intake."""
    from pathlib import Path
    root = Path(runtime_path).resolve() / "intelligence"
    cutoff = timestamp(cutoff)
    if not (root / "research.sqlite3").is_file():
        return dict(status="archive_unavailable")
    versions, _ = inventory(root, cutoff)
    version = versions.get((instrument, "5m"))
    if not version:
        return dict(status="unavailable_as_of_cutoff")
    try:
        bars = archive_frame(root / "data", version)
        result = calculate(bars, session, cutoff, previous_close=previous_close)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        return dict(status="unavailable_invalid_source", error=str(exc)[:160])
    result.update(source=version["source"],version_id=version["id"],observed_at=version["observed_at"],
                  inspected_at=datetime.now(timezone.utc).isoformat(),forecast_issued=False)
    return result


def event_study(events, results, *, evaluated_at, min_dates=20):
    """Summarize completed benchmark-relative reactions clustered by entry session.

    Results are keyed by structured event ID and must contain PIT entry_at,
    exit_at, verified_at, and executed stock/benchmark returns for the same
    fixed horizon specified by the caller.
    """
    evaluated_at = timestamp(evaluated_at)
    by_category = {}
    seen = set()
    for event in events:
        key = event["id"]
        if key in seen or not event.get("verified_publication") or not event.get("instrument"):
            continue
        seen.add(key)
        row = results.get(key)
        if not row or not row.get("officially_verified") or row.get("instrument") != event["instrument"]:
            continue
        known, entry, exit_, verified = (timestamp(value) for value in
            (event["available_at"], row["entry_at"], row["exit_at"], row["verified_at"]))
        if not known < entry <= exit_ <= verified <= evaluated_at:
            continue
        stock, index = number(row.get("stock_return")), number(row.get("benchmark_return"))
        if stock is None or index is None:
            continue
        on = entry.astimezone(IST).date()
        for category in event["categories"]:
            by_category.setdefault(category, {}).setdefault(on, {}).setdefault(
                event["instrument"], []).append(stock - index)
    result = {}
    for category, dates in by_category.items():
        means = [statistics.mean(statistics.mean(a) for a in firms.values()) for firms in dates.values()]
        mean = statistics.mean(means)
        stderr = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else None
        result[category] = dict(trading_dates=len(means), independent_date_floor=min_dates,
                                mean_date_relative_return=mean,
                                descriptive_date_standard_error=stderr,
                                status="descriptive" if len(means) >= min_dates else "insufficient_independent_dates")
    return result
