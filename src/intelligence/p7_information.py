"""Read-only, point-in-time market intelligence for research snapshots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sqlite3
import time as monotonic_clock
from contextlib import closing
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .p7_information_sources import load_disclosures, global_context

IST = ZoneInfo("Asia/Kolkata")
INDEXES = ("NIFTY50", "BANKNIFTY", "INDIAVIX", "NIFTYNEXT50", "NIFTYAUTO",
           "NIFTYENERGY", "NIFTYFMCG", "NIFTYIT", "NIFTYMETAL", "NIFTYPHARMA",
           "NIFTYPSUBANK", "NIFTYREALTY")
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
MAX_FILE_BYTES = 8_000_000


def readonly(path):
    """Read live WAL when available, or the checkpoint without creating sidecars."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    if not Path(str(path) + "-wal").is_file():
        uri += "&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return closing(conn)


def timestamp(value):
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        raise ValueError("A timezone-aware timestamp is required")
    return stamp.astimezone(timezone.utc)


def read_payload(root, record, limit=MAX_FILE_BYTES):
    path = Path(record["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or path.stat().st_size > limit:
        raise ValueError("Archive path or size is outside the read budget")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Archive content failed size or checksum verification")
    return raw


def number(value):
    try:
        val = float(str(value).replace(",", ""))
    except (ValueError, TypeError):
        return None
    return val if np.isfinite(val) else None


def archive_frame(root, version, columns=COLUMNS):
    source = pq.ParquetFile(BytesIO(read_payload(root, version)))
    if source.metadata.num_rows > 40_000:
        raise ValueError("Parquet row budget exceeded")
    return source.read(columns=columns, use_threads=False).to_pandas()


def inventory(root, cutoff):
    with readonly(root / "research.sqlite3") as conn:
        rows = conn.execute(
            """WITH ranked AS (
                   SELECT *, row_number() OVER
                     (PARTITION BY instrument,timeframe ORDER BY observed_at DESC,id DESC) AS rn
                   FROM versions WHERE observed_at<=? AND timeframe IN ('1d','5m')
                 ) SELECT * FROM ranked WHERE rn=1 ORDER BY instrument,timeframe LIMIT 4000""",
            (cutoff.isoformat(),),
        )
        versions = {(r["instrument"], r["timeframe"]): dict(r) for r in rows}
        membership = {}
        for group in ("PHASE3_LIQUID_CURRENT", "NIFTY_TOTAL_MARKET_CURRENT"):
            for row in conn.execute(
                """SELECT * FROM memberships WHERE name=? AND effective_at<=?
                   ORDER BY effective_at DESC,observed_at DESC LIMIT 25""",
                (group, cutoff.isoformat()),
            ):
                known = row["published_at"] if row["verified_publication"] else row["observed_at"]
                if timestamp(known) > cutoff:
                    continue
                for item in json.loads(row["rows"]):
                    key = item.get("instrument")
                    if key is None and item.get("Symbol"):
                        key = "NSE:" + item["Symbol"]
                    if key and key.startswith("NSE:"):
                        previous = membership.get(key, {})
                        sector = item.get("sector") or item.get("Industry") or previous.get("sector")
                        membership[key] = {key: value for key, value in dict(
                            name=item.get("name") or item.get("Company Name") or previous.get("name"),
                            sector=sector, isin=item.get("isin") or item.get("ISIN Code") or previous.get("isin"),
                        ).items() if value and value != "Unclassified"}
                break
    return versions, membership


def daily_frame(root, version, target_day, cutoff):
    d = archive_frame(root / "data", version)
    stamps = pd.to_datetime(d.pop("timestamp"), utc=True)
    # Use vectorized local calendar dates, independent of the provider's candle time.
    days = stamps.dt.tz_convert(IST).dt.tz_localize(None).to_numpy(dtype="datetime64[D]")
    latest = cutoff.astimezone(IST)
    published_by = latest.date() if latest.time() >= time(16) else latest.date() - timedelta(days=1)
    mask = days <= np.datetime64(min(target_day, published_by), "D")
    d = d.loc[mask]
    d.index = pd.DatetimeIndex(days[mask])
    return d[~d.index.duplicated(keep=False)].sort_index().tail(253)


def _official_frame(d, official, target):
    """Use the checksum-verified official bar for its exact session."""
    if official and all(official.get(k) is not None for k in ("open", "high", "low", "close")):
        bar = {k: official.get(k) for k in ("open", "high", "low", "close", "volume")}
        d.loc[pd.Timestamp(target), :] = bar
    return d


def stock_metrics(d, target, official):
    if d.empty or d.index[-1].date() != target:
        return None
    o, h, l, c, v = (d[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume"))
    if not np.isfinite(c[-1]) or c[-1] <= 0:
        return None
    official = official or {}
    prior = official.get("prev_close") or (c[-2] if len(c) >= 2 else None)
    daily_return = number(c[-1] / prior - 1) if prior and prior > 0 else None
    gap = number(o[-1] / prior - 1) if prior and prior > 0 else None
    returns = c[1:] / c[:-1] - 1
    base_volume = float(np.median(v[-21:-1])) if len(v) >= 21 else None
    turnover = official.get("turnover_inr")
    result = dict(
        close=number(c[-1]), return_1d=daily_return, gap=gap,
        turnover_inr=turnover, turnover_close_volume_proxy=number(c[-1] * v[-1]),
        volume=number(v[-1]), relative_volume_20=number(v[-1] / base_volume) if base_volume and base_volume > 0 else None,
        delivery_pct=official.get("delivery_pct"), delivery_quantity=official.get("delivery_quantity"),
        return_5d=number(c[-1] / c[-6] - 1) if len(c) >= 6 else None,
        return_20d=number(c[-1] / c[-21] - 1) if len(c) >= 21 else None,
        above_ma20=bool(c[-1] > c[-20:].mean()) if len(c) >= 20 else None,
        above_ma50=bool(c[-1] > c[-50:].mean()) if len(c) >= 50 else None,
        new_high_252=bool(h[-1] > h[-253:-1].max()) if len(c) >= 253 else None,
        new_low_252=bool(l[-1] < l[-253:-1].min()) if len(c) >= 253 else None,
        realized_vol20=number(returns[-20:].std(ddof=1)) if len(returns) >= 20 else None,
        realized_vol60=number(returns[-60:].std(ddof=1)) if len(returns) >= 60 else None,
        source_quality="official_current" if official else "provider_history_unverified_adjustment",
        history_sessions=len(c), source=official.get("source"), observed_at=official.get("observed_at"),
        delivery_history_observations=official.get("delivery_history_observations"),
        delivery_pct_vs_archive_mean=official.get("delivery_pct_vs_archive_mean"),
    )
    relative = result["relative_volume_20"]
    result["signed_price_volume_proxy"] = daily_return * relative if daily_return is not None and relative is not None else None
    return result


def summarize(stocks):
    def values(key):
        return [row[key] for row in stocks if row.get(key) is not None]

    def avg(key):
        vals = values(key)
        return float(np.mean(vals)) if vals else None

    returns = values("return_1d")
    adv, dec = sum(x > 0 for x in returns), sum(x < 0 for x in returns)
    turnover = sorted(values("turnover_inr"), reverse=True)
    vol = [(row["realized_vol20"], row["realized_vol60"]) for row in stocks
           if row.get("realized_vol20") is not None and row.get("realized_vol60")]
    return dict(
        count=len(stocks), return_coverage=len(returns), advance=adv, decline=dec,
        unchanged=len(returns) - adv - dec, advance_decline_ratio=adv / dec if dec else None,
        advancer_share=adv / len(returns) if returns else None,
        dispersion=float(np.std(returns, ddof=1)) if len(returns) > 1 else None,
        gap_mean=avg("gap"), equal_weight_return_1d=avg("return_1d"),
        equal_weight_return_20d=avg("return_20d"), relative_volume_20=avg("relative_volume_20"),
        above_ma20_share=avg("above_ma20"), above_ma50_share=avg("above_ma50"),
        above_ma20_coverage=len(values("above_ma20")), above_ma50_coverage=len(values("above_ma50")),
        new_high_252_count=sum(values("new_high_252")) if values("new_high_252") else None,
        new_low_252_count=sum(values("new_low_252")) if values("new_low_252") else None,
        high_low_coverage=len(values("new_high_252")),
        volatility_ratio_20_to_60=float(np.median([a / b for a, b in vol])) if vol else None,
        turnover_inr=sum(turnover) if turnover else None, official_turnover_coverage=len(turnover),
        top_10_turnover_share=sum(turnover[:10]) / sum(turnover) if turnover and sum(turnover) else None,
    )


def regime(breadth, reference):
    """Deterministic research classification with fixed thresholds and abstention."""
    if not reference or breadth["return_coverage"] < 50 or breadth["above_ma20_coverage"] < 50:
        return "uncertain"
    mom, participation = reference.get("return_20d"), breadth["above_ma20_share"]
    vol, base_vol = reference.get("realized_vol20"), reference.get("realized_vol60")
    if mom is None or not base_vol or vol is None:
        return "uncertain"
    if vol / base_vol >= 1.35:
        return "high_volatility"
    if mom >= .025 and participation >= .6:
        return "bullish"
    if mom <= -.025 and participation <= .4:
        return "bearish"
    if abs(mom) < .025 and .4 < participation < .6:
        return "sideways"
    return "uncertain"


def correlations(returns, reference):
    if reference is None or not returns:
        return None, None
    frame = pd.concat(returns, axis=1).join(reference.rename("reference"), how="left")
    out = []
    for n in (20, 60):
        end = frame.dropna(subset=["reference"]).tail(n)
        individual = end.corrwith(end.pop("reference")).dropna() if len(end) == n else pd.Series(dtype=float)
        out.append(number(individual.median()) if len(individual) >= 50 else None)
    return tuple(out)


def _calendar_status(runtime, session, cutoff):
    path = runtime / "daily" / "calendar" / "latest.json"
    if not path.is_file() or path.stat().st_size > 1_000_000:
        return "weekend" if session.weekday() >= 5 else "calendar_unavailable"
    data = json.loads(path.read_text(encoding="utf-8"))
    if timestamp(data["fetched_at"]) > cutoff or session.year not in data.get("years", []):
        return "weekend" if session.weekday() >= 5 else "calendar_unavailable_as_of_cutoff"
    holidays = data.get("holidays", {})
    if str(session) in holidays:
        return "holiday"
    if session.weekday() >= 5 and str(session) not in data.get("special_sessions", {}):
        return "weekend"
    return "weekday"


def collect(runtime, session, *, cutoff, mode="post_close", workers=2, deadline=None):
    """Compute an offline snapshot from source versions actually known at cutoff."""
    def budget():
        if deadline is not None and monotonic_clock.monotonic() >= deadline:
            raise TimeoutError("Stage B read exceeded the collection deadline")

    budget()
    root = Path(runtime)
    session = date.fromisoformat(str(session))
    cutoff = timestamp(cutoff)
    opening = datetime.combine(session, time(9, 15), IST)
    close_policy = datetime.combine(session, time(16), IST)
    if mode == "premarket":
        cutoff = min(cutoff, opening)
        day_limit = session - timedelta(days=1)
    elif mode == "post_close" and cutoff >= close_policy:
        cutoff = min(cutoff, datetime.combine(session + timedelta(days=1), time.min, IST))
        day_limit = session
    else:
        raise ValueError("Use premarket or supply a post_close cutoff at or after 16:00 IST")
    cutoff = cutoff.astimezone(timezone.utc)
    root = root.resolve()
    versions, members = inventory(root / "intelligence", cutoff) if (root / "intelligence/research.sqlite3").is_file() else ({}, {})
    disclosed = load_disclosures(root, cutoff, day_limit, members, budget=budget)
    official_by_day = disclosed.pop("official_by_day")
    official_index = disclosed.pop("official_index")
    target = session
    if mode == "premarket":
        target = max(official_by_day, default=None)
        version = versions.get(("NSE:NIFTY50", "1d"))
        if version:
            try:
                bars = daily_frame(root / "intelligence", version, day_limit, cutoff)
                if not bars.empty:
                    bench_day = bars.index[-1].date()
                    target = max(target, bench_day) if target else bench_day
            except (ValueError, OSError, KeyError):
                pass
    stocks, indices, stock_returns, errors = {}, {}, [], {}
    reference = None
    official = {}
    if target is not None:
        official = official_by_day.get(target, {})
        selected = sorted(set(official) | set(members) | {"NSE:" + key for key in INDEXES})
        if len(selected) > 4000:
            raise ValueError("Point-in-time universe exceeds the daily collection budget")

        def metrics(key):
            budget()
            version = versions.get((key, "1d"))
            index = key.removeprefix("NSE:") in INDEXES
            observed = (official_index.get(target, {}) if index else official).get(key)
            try:
                d = daily_frame(root / "intelligence", version, target, cutoff) if version else pd.DataFrame(columns=COLUMNS[1:])
                d = _official_frame(d, observed, target)
                result = stock_metrics(d, target, observed)
                if result is None:
                    return key, None, None, None
                recent = d["close"].pct_change(fill_method=None).tail(60) if len(d) >= 21 else None
                result.update(version_id=version["id"] if version else None,
                              historical_adjustment_verified=False,
                              source=result["source"] or (version["source"] if version else None),
                              observed_at=result["observed_at"] or (version["observed_at"] if version else None),
                              sector=members.get(key, {}).get("sector"))
                return key, result, recent, None
            except (ValueError, OSError, KeyError, TypeError) as exc:
                return key, None, None, str(exc)[:160]

        with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 4))) as pool:
            for start in range(0, len(selected), 32):
                budget()
                for key, result, recent, error in pool.map(metrics, selected[start : start + 32]):
                    if error:
                        errors[key] = error
                    if result is None:
                        continue
                    if key.removeprefix("NSE:") in INDEXES:
                        indices[key] = result
                        if key == "NSE:NIFTY50":
                            reference = recent
                    else:
                        stocks[key] = result
                        if recent is not None and (not official or key in official):
                            stock_returns.append(recent)
    breadth_stocks = {key: row for key, row in stocks.items() if not official or key in official}
    market = summarize(list(breadth_stocks.values()))
    index_ref = indices.get("NSE:NIFTY50")
    market.update(regime=regime(market, index_ref), indices=indices,
                  trend_strength=index_ref.get("return_20d") if index_ref else None,
                  stress=dict(india_vix=indices.get("NSE:INDIAVIX", {}).get("close"),
                              declining_share=market["decline"] / market["return_coverage"] if market["return_coverage"] else None),
                  breadth_universe="Official NSE EQ series" if official else "As-of archived NSE members")
    budget()
    # Stock daily correlation to benchmark is an equal-weight proxy for stock co-movement.
    corr20, corr60 = correlations(stock_returns, reference)
    market.update(median_benchmark_correlation_20=corr20, median_benchmark_correlation_60=corr60,
                  benchmark_correlation_change=corr20 - corr60 if corr20 is not None and corr60 is not None else None)
    sectors = {}
    for name in sorted({r["sector"] for r in breadth_stocks.values() if r["sector"]}):
        row = summarize([r for r in breadth_stocks.values() if r["sector"] == name])
        for period in ("1d", "20d"):
            val = row["equal_weight_return_" + period]
            benchmark = index_ref.get("return_" + period) if index_ref else None
            row["relative_to_nifty_" + period] = val - benchmark if val is not None and benchmark is not None else None
        sectors[name] = row
    market["sector_rotation"] = sorted((n for n, r in sectors.items() if r["relative_to_nifty_20d"] is not None),
                                       key=lambda n: sectors[n]["relative_to_nifty_20d"], reverse=True)
    for key, row in stocks.items():
        sector = sectors.get(row["sector"], {})
        for name, benchmark in (("nifty", index_ref or {}), ("sector", {"return_1d": sector.get("equal_weight_return_1d")})):
            r, b = row["return_1d"], benchmark.get("return_1d")
            if name == "sector" and key in breadth_stocks and b is not None and r is not None:
                n = sector["return_coverage"]
                b = (b * n - r) / (n - 1) if n > 1 else None
            row["relative_to_" + name + "_1d"] = r - b if r is not None and b is not None else None
    sources = disclosed.pop("source_health")
    sources.update(daily_prices=dict(status="available" if stocks else "unavailable",
                                     rows=len(stocks), current_session=str(target) if target else None,
                                     errors=errors), calendar=dict(status=_calendar_status(root, session, cutoff)))
    budget()
    return dict(schema_version="phase7.information.v1", session=str(session), price_session=str(target) if target else None,
                cutoff=cutoff.isoformat(), mode=mode, research_only=True,
                market=market, sectors=sectors, stocks=stocks,
                intraday=dict(status="separate_intraday_cutoff_required"),
                source_health=sources, **disclosed,
                **{"global": global_context(root, versions, cutoff, market, timestamp, archive_frame)})


