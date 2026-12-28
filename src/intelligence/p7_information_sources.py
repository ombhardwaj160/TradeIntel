"""Intake adapters for existing verified immutable public market snapshots."""

from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from io import StringIO
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlparse
from zoneinfo import ZoneInfo
import xml.etree.ElementTree as ET

import pandas as pd

EXCHANGE_HOSTS = {"www.nseindia.com", "nsearchives.nseindia.com", "www.nseindia.in", "nsearchives.nseindia.in"}
GLOBAL_SOURCES = {
    "GIFT_NIFTY": {"www.nseix.com", "nseix.com"},
    "SP500": {"fred.stlouisfed.org", "finance.yahoo.com"},
    "NASDAQ": {"fred.stlouisfed.org", "finance.yahoo.com"},
    "DOW": {"fred.stlouisfed.org", "finance.yahoo.com"},
    "NIKKEI225": {"fred.stlouisfed.org", "indexes.nikkei.co.jp"},
    "HANGSENG": {"www.hsi.com.hk", "www.hkex.com.hk"},
    "USDINR": {"fred.stlouisfed.org", "www.fbil.org.in", "www.rbi.org.in"},
    "BRENT": {"fred.stlouisfed.org", "www.eia.gov"},
    "GOLD": {"www.lbma.org.uk", "www.gold.org"},
    "INDIAVIX": EXCHANGE_HOSTS,
    "VIX": {"fred.stlouisfed.org", "www.cboe.com"},
    "MACRO": {"www.federalreserve.gov", "www.bls.gov", "www.bea.gov", "www.rbi.org.in", "www.mospi.gov.in"},
}


def record_global_observation(runtime, key, *, value=None, headline=None, effective_at, published_at, source):
    """Append an observed release from a permitted source using actual observation time.

    The producer supplies verified source timestamps. Date-only observations
    require a verified release clock before use. Collection never fetches URLs.
    """
    from .p7_information import number, timestamp
    parsed = urlparse(source)
    if parsed.scheme != "https" or parsed.hostname not in GLOBAL_SOURCES.get(key, ()) or parsed.username:
        raise ValueError("Unrecognized public source for this series")
    observed = datetime.now(timezone.utc)
    effective, published = timestamp(effective_at), timestamp(published_at)
    if not effective <= published <= observed:
        raise ValueError("Invalid effective, publication, or observation clocks")
    value = number(value)
    if key == "MACRO":
        headline = str(headline or "").strip()[:500]
        if not headline:
            raise ValueError("Macro releases require a source headline")
    elif value is None or value <= 0:
        raise ValueError("Market observations require a positive finite value")
    path = Path(runtime) / "phase7/p7_information_global.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2)) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS observations (
                series TEXT NOT NULL, effective_at TEXT NOT NULL, published_at TEXT NOT NULL,
                observed_at TEXT NOT NULL, source TEXT NOT NULL, value REAL, headline TEXT,
                PRIMARY KEY(series,effective_at,published_at,source));
            CREATE INDEX IF NOT EXISTS observations_by_time ON observations(series,effective_at,observed_at);
            CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON observations
                BEGIN SELECT RAISE(ABORT, 'immutable observation'); END;
            CREATE TRIGGER IF NOT EXISTS observations_no_delete BEFORE DELETE ON observations
                BEGIN SELECT RAISE(ABORT, 'immutable observation'); END;
        """)
        conn.execute("INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?,?,?)", (
            key, effective.isoformat(), published.isoformat(), observed.isoformat(), source, value, headline))
    return observed.isoformat()


def prospective_global(runtime, cutoff):
    from .p7_information import readonly, timestamp
    path = Path(runtime) / "phase7/p7_information_global.sqlite3"
    rows = {}
    if not path.is_file():
        return rows
    with readonly(path) as conn:
        for key in GLOBAL_SOURCES:
            data = conn.execute(
                """SELECT * FROM observations WHERE series=? AND effective_at<=?
                     AND published_at<=? AND observed_at<=?
                   ORDER BY effective_at DESC, published_at DESC, observed_at DESC LIMIT 200""",
                (key, cutoff.isoformat(), cutoff.isoformat(), cutoff.isoformat()),
            )
            eligible = {}
            for item in data:
                eligible.setdefault(item["effective_at"], dict(item))
                if len(eligible) >= 2:
                    break
            if not eligible:
                continue
            latest, *previous = eligible.values()
            observed, effective = timestamp(latest["observed_at"]), timestamp(latest["effective_at"])
            value = latest["value"]
            rows[key] = dict(status="available" if cutoff - effective <= timedelta(days=4) else "stale",
                             value=value, headline=latest["headline"], source=latest["source"],
                             return_1d=value / previous[0]["value"] - 1 if value and previous and previous[0]["value"] else None,
                             available_at=observed.isoformat(), publication_at=latest["published_at"],
                             session_close_proxy_at=effective.isoformat(),
                             timestamp_policy="explicit source publication and first prospective observation")
    return rows


TICKER = re.compile(r"^[A-Z0-9][A-Z0-9&_.-]{0,39}$")
INDEX_NAMES = {"NIFTY 50": "NIFTY50", "NIFTY BANK": "BANKNIFTY", "INDIA VIX": "INDIAVIX",
               "NIFTY NEXT 50": "NIFTYNEXT50", "NIFTY AUTO": "NIFTYAUTO", "NIFTY ENERGY": "NIFTYENERGY",
               "NIFTY FMCG": "NIFTYFMCG", "NIFTY IT": "NIFTYIT", "NIFTY METAL": "NIFTYMETAL",
               "NIFTY PHARMA": "NIFTYPHARMA", "NIFTY PSU BANK": "NIFTYPSUBANK", "NIFTY REALTY": "NIFTYREALTY"}
EVENT_RULES = {
    "buyback": r"buy.?back",
    "bonus_issue": r"bonus (issue|shares)|issue of bonus",
    "split": r"stock split|sub.?division|split of",
    "dividend": r"\bdividend",
    "order_win": r"work order|order(s)? (won|received)|award of (order|contract)|letter of award",
    "management_change": r"appointment|resignation|cessation|re.?appointment",
    "acquisition": r"acquisition|merger|amalgamation",
    "regulatory_action": r"regulatory action|show cause|\bpenalty|\bsebi order",
    "promoter_transaction": r"promoter.*(sell|sale|purchase|acqui|dispos|pledge)|insider trading",
    "credit_rating": r"credit rating|rating (upgrade|downgrade)|rating agency",
    "policy_change": r"government policy|cabinet approval|import duty|export duty",
    "sector_development": r"industry outlook|sector outlook|sector update",
    "guidance": r"revenue guidance|earnings guidance|corporate guidance|profit guidance",
    "litigation_disruption": r"litigation|shutdown|labour strike|disruption|fire incident",
    "shareholding": r"shareholding pattern|shareholding change",
    "financial_results": r"financial results|quarterly results|earnings release",
    "earnings_announcement": r"earnings call|earnings conference|investor call",
}
RULES = {kind: re.compile(pattern, re.I) for kind, pattern in EVENT_RULES.items()}


def exchange_date(value):
    return datetime.strptime(str(value).strip(), "%d-%b-%Y").date()


def publication(value):
    from .p7_information import IST
    if not value:
        return None
    try:
        return datetime.strptime(value, "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
    except (ValueError, TypeError):
        return None


def normalize(rows):
    for row in rows:
        yield {key.strip(): value.strip() for key, value in row.items()
               if isinstance(key, str) and isinstance(value, str)}


def bhavcopy(raw, target):
    from .p7_information import number
    fields = dict(open="OPEN_PRICE", high="HIGH_PRICE", low="LOW_PRICE", close="CLOSE_PRICE",
                  volume="TTL_TRD_QNTY", prev_close="PREV_CLOSE", delivery_pct="DELIV_PER",
                  delivery_quantity="DELIV_QTY")
    rows = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if not set(fields.values()) <= {str(k).strip() for k in (rows.fieldnames or [])}:
        raise ValueError("Unexpected NSE equity archive schema")
    result, duplicates = {}, set()
    for row in normalize(rows):
        if row.get("SERIES") != "EQ" or exchange_date(row.get("DATE1")) != target:
            continue
        symbol = row.get("SYMBOL", "")
        if not TICKER.fullmatch(symbol):
            continue
        item = {key: number(row.get(field)) for key, field in fields.items()}
        prices = [item[k] for k in ("open", "high", "low", "close", "prev_close")]
        if (not all(p is not None and p > 0 for p in prices) or item["volume"] is None or
                item["volume"] <= 0 or prices[1] < max(prices[0], prices[2], prices[3]) or
                prices[2] > min(prices[0], prices[3])):
            continue
        if item["delivery_pct"] is not None and not 0 <= item["delivery_pct"] <= 100:
            item["delivery_pct"] = None
        if item["delivery_quantity"] is not None and not 0 <= item["delivery_quantity"] <= item["volume"]:
            item["delivery_quantity"] = None
        turnover = number(row.get("TURNOVER_LACS"))
        item["turnover_inr"] = turnover * 100_000 if turnover is not None and turnover >= 0 else None
        if symbol in result:
            duplicates.add(symbol)
        result[symbol] = item
    return {"NSE:" + key: item for key, item in result.items() if key not in duplicates}


def official_indices(raw, latest_day):
    from .p7_information import number
    result = defaultdict(dict)
    for row in normalize(csv.DictReader(StringIO(raw.decode("utf-8-sig")))):
        key = INDEX_NAMES.get(row.get("Index Name", "").upper())
        if not key:
            continue
        on = datetime.strptime(row["Index Date"], "%d-%m-%Y").date()
        if on > latest_day:
            continue
        fields = {"open": "Open Index Value", "high": "High Index Value", "low": "Low Index Value",
                  "close": "Closing Index Value", "volume": "Volume"}
        item = {name: number(row.get(col)) for name, col in fields.items()}
        if not all(item[k] is not None and item[k] > 0 for k in ("open", "high", "low", "close")):
            continue
        points = number(row.get("Points Change"))
        item["prev_close"] = item["close"] - points if points is not None else None
        result[on]["NSE:" + key] = item
    return result


def structured_event(headline, symbol, reported, observed, source, membership, *, verified, provider_id=None):
    from .p7_information import IST
    headline = re.sub(r"\s+", " ", headline).strip()[:1600]
    if not headline or reported is None or reported > observed:
        return None
    ident = "NSE:" + symbol if symbol and TICKER.fullmatch(symbol) else None
    tags = [tag for tag, rule in RULES.items() if rule.search(headline)]
    # Hypotheses describe the filing text and require independent event-study evidence.
    directional=None
    if verified and re.search(r'\b(?:rating downgrade|downgraded|production halted|plant shutdown)\b',headline,re.I):
        directional='potential downside'
    if verified and re.search(r'\b(?:rating upgrade|upgraded|letter of award)\b',headline,re.I):
        directional='potential upside' if directional is None else 'mixed'
    effective_at = reported.isoformat()
    trade_date = reported.astimezone(IST).date()
    normalized = re.sub(r"[\W_]+", " ", headline.casefold()).strip()
    signature = [ident, str(trade_date), normalized]
    digest = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    return dict(
        id=digest, provider_record_id=provider_id, instrument=ident, sector=membership.get(ident, {}).get("sector"),
        company_name=membership.get(ident, {}).get("name"), publication_at=effective_at,
        observed_at=observed.isoformat(), available_at=observed.isoformat(), source=source,
        verified_publication=verified, source_credibility="official_exchange" if verified else "publisher_reported",
        headline=headline, categories=tags or ["other"], novelty="first_distinct_headline_this_day",
        relevance="ticker_direct" if ident else "market_unresolved",
        directional_impact_hypothesis=directional, impact_duration_sessions_hypothesis=3 if directional else None,
        uncertainty="high", earnings_surprise=None,
    )


def announcements(raw, observed, source, membership, lower_bound):
    rows = json.loads(raw)
    if isinstance(rows, dict):
        rows = rows.get("data")
    if not isinstance(rows, list) or len(rows) > 12_000:
        raise ValueError("Unexpected disclosure schema or row budget")
    for row in rows:
        if not isinstance(row, dict):
            continue
        published = publication(row.get("exchdisstime"))
        headline = " · ".join(str(row[k]) for k in ("desc", "attchmntText") if row.get(k))
        if published and published >= lower_bound:
            event = structured_event(headline, row.get("symbol"), published, observed, source, membership,
                                     verified=True, provider_id=row.get("seq_id"))
            if event:
                yield event


def publisher_headlines(raw, observed, source, membership, lower_bound):
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("XML DTD and entity declarations are excluded")
    # Guarded: DTD and ENTITY declarations explicitly rejected above.
    for item in ET.fromstring(raw).iter("item"):  # nosec B314
        try:
            posted = parsedate_to_datetime(item.findtext("pubDate"))
        except (TypeError, ValueError):
            continue
        if posted.tzinfo is None or posted < lower_bound:
            continue
        event = structured_event(item.findtext("title") or "", None, posted, observed, source, membership,
                                 verified=False, provider_id=item.findtext("guid"))
        if event:
            yield event


def institutional(kind, raw, observed, source, latest_day, lower_day, membership):
    from .p7_information import number
    rows = json.loads(raw)
    if kind == "fii_dii":
        by_session = defaultdict(dict)
        if not isinstance(rows, list):
            raise ValueError("Unexpected FII/DII schema")
        for item in rows:
            day = exchange_date(item["date"])
            category = str(item["category"]).upper()
            key = "dii_net_crore" if category == "DII" else "fii_fpi_net_crore" if "FII" in category or "FPI" in category else None
            if key and lower_day <= day <= latest_day:
                by_session[day][key] = number(item["netValue"])
        for day, values in by_session.items():
            if len(values) == 2 and all(val is not None for val in values.values()):
                yield dict(kind=kind, session=str(day), **values,
                           observed_at=observed.isoformat(), source=source, quality="official_provisional")
        return
    if not isinstance(rows, dict):
        raise ValueError("Unexpected large trade schema")
    for name in ("bulk", "block"):
        for item in rows.get(name.upper() + "_DEALS_DATA", []):
            day = exchange_date(item["date"])
            symbol, side = item["symbol"], item["buySell"].upper()
            qty, price = number(item["qty"]), number(item["watp"])
            if (not lower_day <= day <= latest_day or not TICKER.fullmatch(symbol) or
                    side not in ("BUY", "SELL") or not qty or qty < 0 or not price or price < 0):
                continue
            key = "NSE:" + symbol
            yield dict(kind=name, session=str(day), instrument=key, sector=membership.get(key, {}).get("sector"),
                       participant=str(item["clientName"])[:250], side=side, quantity=qty, price=price,
                       observed_at=observed.isoformat(), source=source, quality="official_disclosed_trade")


def load_disclosures(runtime, cutoff, latest_day, membership, *, budget=lambda: None):
    from .p7_information import IST, read_payload, readonly, timestamp
    root = runtime / "phase4" / "intake"
    keys = {"delivery", "official_index", "announcements", "publisher_news", "fii_dii", "bulk", "block"}
    health = {key: {"status": "unavailable", "rows": 0} for key in sorted(keys)}
    reports, indices, events, deals = {}, {}, {}, {}
    errors = []
    lower = cutoff - timedelta(days=7)
    lower_day = lower.astimezone(IST).date()
    db = root / "snapshots.sqlite3"
    if db.is_file():
        with readonly(db) as conn:
            rows = conn.execute("""SELECT body FROM snapshots
                WHERE json_extract(body,'$.first_observed_at')<=?
                  AND json_extract(body,'$.first_observed_at')>=?
                ORDER BY json_extract(body,'$.first_observed_at') DESC,id LIMIT 2000""",
                (cutoff.isoformat(), (cutoff - timedelta(days=46)).isoformat()))
            snapshots = [json.loads(row["body"]) for row in reversed(rows.fetchall())]
    else:
        snapshots = []
    for record in snapshots:
        budget()
        source = record["source"]
        scheme, host = urlparse(source).scheme, urlparse(source).hostname
        if scheme != "https" or host not in (EXCHANGE_HOSTS | {"economictimes.indiatimes.com"}):
            continue
        observed = timestamp(record["first_observed_at"])
        if observed > cutoff:
            continue
        kind = record["kind"]
        try:
            if kind in ("bhavcopy_delivery", "daily_bhavcopy_delivery"):
                day = date.fromisoformat(record["report_date"])
                if day > latest_day or (latest_day - day).days > 45:
                    continue
                data = bhavcopy(read_payload(root, record), day)
                for item in data.values():
                    item.update(source=source, observed_at=observed.isoformat(), snapshot_sha256=record["sha256"])
                if data:
                    reports[day] = data
            elif kind == "phase6_official_index" and observed >= lower:
                for day, data in official_indices(read_payload(root, record), latest_day).items():
                    for item in data.values():
                        item.update(source=source, observed_at=observed.isoformat(), snapshot_sha256=record["sha256"])
                    indices[day] = data
            elif kind in ("announcements", "daily_announcements", "financial_news_rss") and observed >= lower:
                rss = kind == "financial_news_rss"
                parser = publisher_headlines if rss else announcements
                for event in parser(read_payload(root, record), observed, source, membership, lower):
                    events.setdefault(event["id"], event)
            elif kind in ("fii_dii", "daily_fii_dii", "daily_bulk_block", "current_bulk_block") and observed >= lower:
                for item in institutional("fii_dii" if "fii" in kind else "bulk_block",
                                          read_payload(root, record), observed, source, latest_day, lower_day, membership):
                    data_key = tuple(item.get(k) for k in ("kind", "session", "instrument", "participant", "side", "quantity", "price"))
                    previous = deals.get(data_key)
                    revised = item["kind"] == "fii_dii" and previous and any(
                        item[k] != previous[k] for k in ("dii_net_crore", "fii_fpi_net_crore"))
                    if not previous or revised:
                        deals[data_key] = item
        except (ValueError, OSError, KeyError, TypeError, csv.Error, ET.ParseError) as exc:
            errors.append(dict(kind=kind, error=str(exc)[:160]))
    for day, report in reports.items():
        recent = [values for d, values in sorted(reports.items()) if d < day and (day - d).days <= 45][-20:]
        for key, item in report.items():
            prev = [past[key]["delivery_pct"] for past in recent if key in past and past[key]["delivery_pct"] is not None]
            item["delivery_history_observations"] = len(prev)
            if len(prev) >= 5 and item["delivery_pct"] is not None:
                item["delivery_pct_vs_archive_mean"] = item["delivery_pct"] - sum(prev) / len(prev)
    def mark(name, values):
        if values:
            newest = max(values, key=lambda r: r["observed_at"])
            current = timestamp(newest["observed_at"])
            health[name] = dict(status="available" if cutoff - current <= timedelta(days=4) else "stale",
                                rows=len(values), observed_at=newest["observed_at"], source=newest["source"])
    mark("delivery", [i for i in reports.get(max(reports, default=None), {}).values() if i["delivery_pct"] is not None])
    mark("official_index", list(indices.get(max(indices, default=None), {}).values()))
    mark("announcements", [i for i in events.values() if i["verified_publication"]])
    mark("publisher_news", [i for i in events.values() if not i["verified_publication"]])
    for key in ("fii_dii", "bulk", "block"):
        mark(key, [i for i in deals.values() if i["kind"] == key])
    health["snapshot_errors"] = errors
    return dict(official_by_day=reports, official_index=indices,
                events=sorted(events.values(), key=lambda r: r["observed_at"], reverse=True),
                institutional=sorted(deals.values(), key=lambda r: r["observed_at"], reverse=True),
                source_health=health)


def global_context(root, versions, cutoff, market, timestamp, archive_frame):
    """Use first observed vintage and exchange-local daily-session timestamps."""
    from .p7_information import IST, number
    venues = {
        "SP500": ("America/New_York", time(16, 30)), "NASDAQ": ("America/New_York", time(16, 30)),
        "DOW": ("America/New_York", time(16, 30)), "VIX": ("America/New_York", time(16, 30)),
        "NIKKEI225": ("Asia/Tokyo", time(16)), "HANGSENG": ("Asia/Hong_Kong", time(17)),
    }
    keys = ("GIFT_NIFTY", "SP500", "NASDAQ", "DOW", "NIKKEI225", "HANGSENG",
            "USDINR", "BRENT", "GOLD", "INDIAVIX", "VIX", "MACRO")
    data = {key: dict(status="unavailable", value=None) for key in keys}
    for key in keys:
        version = versions.get(("GLOBAL:" + key, "1d"))
        if not version:
            continue
        if key not in venues:
            data[key]["timestamp_policy"] = "require market-specific source publication and observation time"
            continue
        try:
            zone, minimum = venues[key]
            bars = archive_frame(root / "intelligence/data", version, ["timestamp", "close"])
            bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
            local = bars["timestamp"].dt.tz_convert(ZoneInfo(zone))
            # Reject daily labels and early clock times instead of guessing an
            # ambiguous session date. Holidays remain gaps in source series.
            sufficient = (local.dt.hour * 60 + local.dt.minute) >= (minimum.hour * 60 + minimum.minute)
            bars = bars.loc[bars["timestamp"].le(cutoff) & sufficient & (local.dt.dayofweek < 5)]
            bars = bars.drop_duplicates("timestamp", keep=False).sort_values("timestamp").tail(2)
            if bars.empty:
                data[key]["timestamp_policy"] = "quarantined daily labels without an eligible venue close timestamp"
                continue
            last = bars["timestamp"].iloc[-1]
            source_at = timestamp(last.isoformat())
            score = bars["close"].pct_change(fill_method=None).iloc[-1]
            data[key] = dict(status="available" if cutoff - source_at <= timedelta(days=4) else "stale",
                             value=number(bars["close"].iloc[-1]), return_1d=number(score),
                             available_at=max(source_at, timestamp(version["observed_at"])).isoformat(),
                             session_close_proxy_at=source_at.isoformat(), source=version["source"],
                             timestamp_policy="provider close-time proxy plus first observed archive vintage")
        except (ValueError, OSError, TypeError, KeyError) as exc:
            data[key]["error"] = str(exc)[:160]
    # The daily marker is the observation time of the current vintage. A later
    # marker cannot expose older rows to a historical decision.
    for field, key in (("us_ret1", "SP500"), ("vix_change", "VIX")):
        marker = root / "daily/global" / (field + ".json")
        try:
            if marker.is_file() and marker.stat().st_size <= 8192:
                doc = json.loads(marker.read_text(encoding="utf-8"))
                known = timestamp(doc["observed_at"])
                folder = marker.parent.resolve()
                path = Path(doc["path"]).resolve()
                if known <= cutoff and path.is_relative_to(folder) and path.stat().st_size <= 1_000_000:
                    bars = pd.read_parquet(path, columns=["available_at", field])
                    stamp = pd.to_datetime(bars.available_at, utc=True)
                    local = stamp.dt.tz_convert(ZoneInfo("America/New_York"))
                    eligible = bars[stamp.le(cutoff) & ((local.dt.hour * 60 + local.dt.minute) >= 990) &
                                    (local.dt.dayofweek < 5)].sort_values("available_at")
                    if not eligible.empty:
                        row = eligible.iloc[-1]
                        close_proxy = timestamp(row["available_at"])
                        prior = data[key].get("session_close_proxy_at")
                        if not prior or close_proxy > timestamp(prior):
                            ret = number(row[field])
                            data[key] = dict(status="available" if cutoff - close_proxy <= timedelta(days=4) else "stale",
                                             value=None, return_1d=ret / 100 if ret is not None else None,
                                             available_at=max(known, close_proxy).isoformat(), session_close_proxy_at=close_proxy.isoformat(),
                                             source=doc["source"], timestamp_policy=doc["availability"])
        except (ValueError, OSError, TypeError, KeyError) as exc:
            data[key]["daily_cache_error"] = str(exc)[:160]
    local = market["indices"].get("NSE:INDIAVIX")
    if local:
        observed = local.get("observed_at")
        status = "available" if observed and cutoff - timestamp(observed) <= timedelta(days=4) else "stale"
        data["INDIAVIX"] = dict(status=status, value=local["close"], return_1d=local["return_1d"],
                                source=local.get("source"), available_at=local.get("observed_at"))
    for key, observation in prospective_global(root, cutoff).items():
        prior = data[key].get("session_close_proxy_at")
        if not prior or timestamp(observation["session_close_proxy_at"]) >= timestamp(prior):
            data[key] = observation
    from .p7_public_feeds import fx_context
    try:
        delayed=fx_context(root,cutoff)
        if delayed and data['USDINR']['status']!='available':data['USDINR']=delayed
    except (ValueError,OSError,KeyError) as exc:
        data['USDINR']['source_error']=str(exc)[:160]
    return data
