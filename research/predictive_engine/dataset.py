"""Build a versioned, as-traded NSE EQ research panel from sealed archive vintages."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.intelligence.phase10_stock import percentile
from src.intelligence.v2_stock_features import Panel
from engine import KEY, MARKET, STOCK, benchmark_window

RAW_FIELDS = ["day", "exchange", "isin", "symbol", "series", "price_basis", "archive_sha256",
              "open", "high", "low", "close", "volume", "official_previous_close"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def source(path, sha256, before, *, columns=RAW_FIELDS):
    if digest(path) != sha256:
        raise ValueError(f"Archive pin mismatch: {path}")
    return pq.read_table(path, columns=columns, filters=[("day", "<", before)]).to_pandas()


def add_archive_gap(dates):
    """Restore uncollected calendar slots from the 2021 acquisition calendar.

    The source tranche applied a last-N-session limit. The pre-limit calendar
    in acquire_phase11.py excludes Republic Day during this missing span.
    """
    gap = pd.bdate_range("2021-01-01", "2021-02-15").strftime("%Y-%m-%d")
    return sorted(set(dates).union(day for day in gap if day != "2021-01-26"))


def load_archive(prior, stop):
    archives, pins, dates, special = [], [], [], []
    for year in ("_2020", "_2021", "", None):
        if year is None:
            inventory = prior / "sunday_20261206/HISTORICAL_DATA_INVENTORY.json"
            record = read(inventory)
            px = record["panel"]
            slate, unusual = record["session_slate"], []
        else:
            inventory = prior / f"phase11/PHASE11_ARCHIVE_RECEIPT{year}.json"
            px = read(inventory)
            calendar = read(prior / f"phase11/NSE_ARCHIVE_SLATE{year}.json")
            slate, unusual = calendar["regular"], calendar["special_only"]
        archives.append(source(px["path"], px["sha256"], stop))
        pins.append(dict(path=px["path"], sha256=px["sha256"], receipt=str(inventory),
                         receipt_sha256=digest(inventory), rows_read=len(archives[-1])))
        dates.extend(slate + unusual)
        special.extend(unusual)
    bridge = prior / "sunday_20261206/SPECIAL_SESSION_BRIDGE.json"
    info = read(bridge)
    entry = info
    bridge_fields = [name for name in RAW_FIELDS if name != "archive_sha256"]
    archives.append(source(entry["path"], entry["sha256"], stop, columns=bridge_fields)
                    .assign(archive_sha256=entry["raw_sha256"]))
    pins.append(dict(path=entry["path"], sha256=entry["sha256"], receipt=str(bridge),
                     receipt_sha256=digest(bridge), rows_read=len(archives[-1])))
    special.append("2022-10-24")
    dates.append("2022-10-24")
    all_bars = pd.concat(archives, ignore_index=True)
    if all_bars.duplicated(["day", "exchange", "symbol", "series"]).any():
        raise ValueError("Repeated exchange ticker/session/series")
    return all_bars, [day for day in add_archive_gap(dates) if day < stop], set(special), pins


def make_panel(prior, destination, stop):
    raw, slate, special, pins = load_archive(prior, stop)
    archive_missing = sorted(set(slate) - set(raw.day))
    equity = raw.loc[(raw.exchange == "NSE") & (raw.series == "EQ")
                     & raw["isin"].str.fullmatch(r"INE[A-Z0-9]{9}", na=False)].copy()
    ambiguous = equity.duplicated(["day", "exchange", "isin"], keep=False)
    px = equity[["open", "high", "low", "close", "official_previous_close", "volume"]]
    valid = (np.isfinite(px) & (px > 0)).all(axis=1)
    valid &= equity.low.le(equity[["open", "close"]].min(axis=1))
    valid &= equity.high.ge(equity[["open", "close"]].max(axis=1))
    accepted = equity.loc[valid & ~ambiguous]
    observed_universe = accepted.groupby("day").size()
    raw_count, bad_identity, bad_prices = len(raw), int(ambiguous.sum()), int((~valid).sum())
    del raw, equity, px
    panel = Panel(accepted, slate)
    # Archive-prev-close breaks and known actions invalidate each return path.
    # Keep specials in the lookback but exclude them from forecast and entry.
    closes = pd.Series(np.cumprod(1 + np.nan_to_num(panel.market, nan=0.0)), index=slate)
    closes.loc[~np.isfinite(panel.market)] = np.nan
    full_market_sd = pd.Series(panel.market, index=slate).rolling(20).std()
    source_day = accepted.groupby("day").archive_sha256.agg(["first", "nunique"])
    if source_day["nunique"].ne(1).any():
        raise ValueError("More than one admitted archive version on the same date")
    lookup = accepted.set_index(["day", "exchange", "isin", "symbol", "series"], verify_integrity=True)
    del accepted
    frame_batch, coverage = [], []
    partial = destination.with_suffix(".partial.parquet")
    writer = None
    next_path = []
    try:
        for i in range(len(slate) - 1):
            day, entry = slate[i:i+2]
            if day in special or entry in special:
                continue
            next_path.append([day, entry])
            summary = dict(session=day, label_end=entry, universe=int(observed_universe.get(day, 0)),
                           feature_rows=0, labels=0, source_sha256=str(source_day.at[day, "first"]) if day in source_day.index else None)
            coverage.append(summary)
            if i < 30 or day not in source_day.index:
                continue
            frame, ids, _ = panel.features(i)
            if frame.empty:
                continue
            close_and_vol = panel.v[i-19:i+1, ids]
            frame["adv20"] = close_and_vol.mean(axis=0)
            frame["value20"] = (close_and_vol * panel.c[i-19:i+1, ids]).mean(axis=0)
            frame["market_ret1"] = benchmark_window(closes, slate, day, 1)
            frame["market_ret5"] = benchmark_window(closes, slate, day, 5)
            frame["market_ret20"] = benchmark_window(closes, slate, day, 20)
            frame["market_vol20"] = full_market_sd.at[day]
            market = panel.ret[i, np.isfinite(panel.ret[i])]
            frame["breadth"] = (market > 0).mean() if len(market) else np.nan
            frame["dispersion"] = market.std() if len(market) else np.nan
            frame["trend"], frame["volatility"] = panel.regime(i)
            frame["sector_missing"] = True
            frame["factor"] = ((percentile(frame.negative_volatility20) + percentile(frame.liq_quality)) / 2
                               if len(frame) >= 20 else np.nan)
            frame["target"], frame["residual_target"], _ = panel.label(i, ids, frame.beta20)
            frame["close_to_close"] = panel.ret[i+1, ids]
            label_key = pd.MultiIndex.from_tuples([(entry, *key) for key in frame.index], names=lookup.index.names)
            next_bar = lookup.reindex(label_key)
            for field in ("open", "high", "low", "close", "volume", "official_previous_close"):
                frame["entry_" + field] = next_bar[field].to_numpy(dtype=np.float64)
            frame["downside"] = (frame.entry_low / frame.entry_open - 1).where(frame.target.notna())
            frame["session"], frame["label_end"] = day, entry
            frame["source_sha256"] = summary["source_sha256"]
            frame["label_sha256"] = str(source_day.at[entry, "first"]) if entry in source_day.index else None
            frame = frame.reset_index()
            frame = frame[[*KEY, "label_end", "source_sha256", "label_sha256", *STOCK, *MARKET,
                           "factor", "adv20", "value20", "origin_close", "trend", "volatility", "sector_missing",
                           "target", "residual_target", "close_to_close", "downside",
                           "entry_open", "entry_high", "entry_low", "entry_close", "entry_volume", "entry_official_previous_close"]]
            # Keep prices at source precision for one-tick continuity and execution checks.
            cols = [*STOCK, *MARKET, "factor", "target", "residual_target", "close_to_close", "downside"]
            frame[cols] = frame[cols].astype(np.float32)
            summary.update(feature_rows=len(frame), labels=int(frame.target.notna().sum()),
                           market_context=int(frame[list(MARKET)].notna().all(axis=1).sum()))
            frame_batch.append(frame)
            # Keep early groups small and permit Parquet filter pushdown by session.
            if len(frame_batch) == 10:
                writer = flush(partial, writer, frame_batch)
        if frame_batch:
            writer = flush(partial, writer, frame_batch)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("Empty research panel")
    partial.replace(destination)
    manifest = dict(schema=1, evidence="retrospective exploratory NSE EQ archive",
                    original_release_clocks_verified=False, sources=pins,
                    raw_rows=raw_count, identity_ambiguous_rows=bad_identity,
                    price_or_volume_invalid_rows=bad_prices, rows=sum(x["feature_rows"] for x in coverage),
                    labels=sum(x["labels"] for x in coverage), dates=coverage,
                    source_missing_sessions=archive_missing, special_sessions=sorted(set(slate) & special),
                    source_slate=slate, traded_pairs=next_path, byte_size=destination.stat().st_size,
                    path=str(destination), sha256=digest(destination),
                    strict_point_in_time_rows=0,
                    feature_basis="Unadjusted bar features with dated identity, prior-close tick checks, ambiguity and known action rejection. Market is equal-weight NSE EQ breadth/return, not NIFTY. No sector mappings.")
    write_json(destination.with_name("dataset_manifest.json"), manifest)
    return manifest


def flush(path, writer, batch):
    data = pd.concat(batch, ignore_index=True)
    for col in ("source_sha256", "label_sha256"):
        data[col] = data[col].astype("string")
    table = pa.Table.from_pandas(data, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
    writer.write_table(table)
    batch.clear()
    return writer

