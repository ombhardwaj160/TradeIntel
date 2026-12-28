"""Build origin feature and path evidence from the corrected research panel."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from barriers import label_paths, policy_distances, setup_tags
from dataset import digest, load_archive, read, write_json
from src.intelligence.v2_stock_features import Panel

IDENTITY = ["exchange", "isin", "symbol", "series"]
KEY = ["session", *IDENTITY]
FEATURES = ["ret1", "momentum5", "momentum20", "relative_volume", "negative_volatility20",
            "residual1", "residual_momentum5", "liq_quality", "drawdown20", "gap1", "vol_expansion",
            "market_ret5", "market_ret20", "breadth", "dispersion", "atr14", "range_ratio",
            "close_location", "volume_pressure", "breakout_rejection", "market_relative",
            "support_distance", "resistance_distance", "stop_pct", "target_pct", "horizon"]
ORIGIN_FIELDS = [f for f in FEATURES[:15] if f not in ("atr14",)] + [
    "factor", "adv20", "value20", "origin_close", "source_sha256", "trend", "volatility", "sector_missing"]
MODEL_COLUMNS = [*KEY, "policy", "setup", *FEATURES, "origin_close", "adv20", "value20", "entry_session",
                 "planned_end", "crosses_special", "event", "event_day", "entry", "exit", "mfe",
                 "mae", "terminal", "conservative_return", "factor"]


def archive(prior, source_dir, stop):
    manifest = read(source_dir / "dataset_manifest.json")
    raw, slate, special, pins = load_archive(prior, stop)
    if (slate != manifest["source_slate"]
            or [p["sha256"] for p in pins] != [p["sha256"] for p in manifest["sources"]]):
        raise ValueError("Archive receipts differ from corrected research panel")
    good = ((raw.exchange == "NSE") & (raw.series == "EQ")
            & raw["isin"].str.fullmatch(r"INE[A-Z0-9]{9}", na=False) & raw.price_basis.eq("as_traded"))
    basic = ["open", "high", "low", "close", "official_previous_close", "volume"]
    good &= (np.isfinite(raw[basic]) & (raw[basic] > 0)).all(axis=1)
    good &= raw.low.le(raw[["open", "close"]].min(axis=1)) & raw.high.ge(raw[["open", "close"]].max(axis=1))
    bars = raw.loc[good].copy()
    duplicated = bars.duplicated(["day", "exchange", "isin"], keep=False)
    return bars.loc[~duplicated], slate, special, pins, int((~good).sum()), int(duplicated.sum())


def origin_context(panel, high, low, i, ids, origin):
    close = panel.c[i, ids]
    c0 = panel.c[i-14:i, ids]
    hi, lo = high[i-13:i+1, ids], low[i-13:i+1, ids]
    tr = np.maximum(hi-lo, np.maximum(abs(hi-c0), abs(lo-c0)))
    support = low[i-20:i, ids].min(axis=0)
    resistance = high[i-20:i, ids].max(axis=0)
    width = resistance-support
    location = np.divide(close-support, width, out=np.full(len(ids), np.nan), where=width>0)
    origin["atr14"] = tr.mean(axis=0) / close
    origin["range_ratio"] = width / close
    origin["close_location"] = np.clip(location, 0., 1.)
    origin["volume_pressure"] = origin.relative_volume * (2*origin.close_location - 1)
    origin["breakout_rejection"] = (hi[-1] > resistance) & (close < resistance)
    origin["market_relative"] = origin.momentum5 - origin.market_ret5
    origin["support"], origin["resistance"] = support, resistance
    origin["support_distance"] = 1-support/close
    origin["resistance_distance"] = resistance/close-1
    origin["setup"] = setup_tags(origin.atr14, origin.momentum5, origin.close_location, origin.relative_volume)
    return origin


def create(root, prior, source_dir, plan):
    source_meta = read(source_dir / "dataset_manifest.json")
    panel_file = source_dir / "panel.parquet"
    if digest(panel_file) != source_meta["sha256"]:
        raise ValueError("Corrected panel pin changed")
    bars, slate, special, pins, invalid, duplicates = archive(prior, source_dir, plan["cutoff"])
    stock = Panel(bars, slate)
    indexed = bars.set_index(["day", *IDENTITY])
    high, low = (indexed[name].unstack(IDENTITY).reindex(index=slate, columns=stock.keys).to_numpy(float)
                 for name in ("high", "low"))
    del indexed, bars
    regular = [day for day in slate if day not in special]
    offset = {day: i for i, day in enumerate(slate)}
    ix = {day: i for i, day in enumerate(regular)}
    planned = max(p["horizon"] for p in plan["policies"])
    present = pd.read_parquet(panel_file, columns=[*KEY, *ORIGIN_FIELDS])
    if present.duplicated(KEY).any() or present.session.max() >= plan["cutoff"]:
        raise ValueError("Invalid corrected origin keys")
    destination = root / "opportunity_panel.parquet"
    partial = destination.with_suffix(".partial")
    counts = {}
    available_origins = set()
    total = 0
    writer = None
    try:
        for day, frame in present.groupby("session", sort=True):
            if day not in ix or ix[day] + planned >= len(regular) or day < plan["windows"]["train"][0]:
                continue
            if not any(start <= day < end for start, end in plan["windows"].values()):
                continue
            slot = offset[day]
            if slot < 20:
                continue
            slots = np.array([offset[d] for d in regular[ix[day]+1:ix[day]+planned+1]])
            crossed = np.diff(np.r_[slot, slots]) > 1
            if crossed[0]:
                continue
            ids = stock.keys.get_indexer(pd.MultiIndex.from_frame(frame[IDENTITY]))
            if (ids < 0).any() or not np.allclose(stock.c[slot, ids], frame.origin_close, rtol=0, atol=1e-8):
                raise ValueError("Origin identity/price does not match its archived bar")
            frame = origin_context(stock, high, low, slot, ids, frame.reset_index(drop=True))
            legs = np.ix_(slots, ids)
            paths = np.stack([a[legs].T for a in (stock.o, high, low, stock.c, stock.boundary)], axis=2)
            gap = np.minimum(.035, 1.5*np.maximum(-frame.negative_volatility20.to_numpy(), .002))
            result = []
            for policy in plan["policies"]:
                horizon = policy["horizon"]
                down, up = policy_distances(frame, policy)
                scenario = label_paths(paths, frame.origin_close, down, up, horizon, gap=gap,
                                       tick=plan["market_assumptions"]["tick"], blocked=np.maximum.accumulate(crossed))
                end = regular[ix[day] + horizon]
                part = frame.assign(policy=policy["id"], stop_pct=down, target_pct=up, horizon=horizon,
                                    entry_session=regular[ix[day]+1], planned_end=end,
                                    crosses_special=bool(crossed[:horizon].any())).join(scenario)
                part[[*FEATURES, "mfe", "mae", "terminal", "conservative_return"]] = (
                    part[[*FEATURES, "mfe", "mae", "terminal", "conservative_return"]].astype("float32"))
                part = part[[*MODEL_COLUMNS, "source_sha256", "sector_missing", "optimistic_exit",
                             "support", "resistance", "trend", "volatility"]]
                result.append(part)
                leaves = counts.setdefault(policy["id"], {})
                for event, n in part.event.value_counts().items():
                    leaves[event] = leaves.get(event, 0) + int(n)
            data = pd.concat(result, ignore_index=True)
            table = pa.Table.from_pandas(data, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
            writer.write_table(table)
            total += len(data)
            available_origins.add(day)
    finally:
        if writer is not None:
            writer.close()
    if not writer:
        raise ValueError("No opportunity rows")
    partial.replace(destination)
    info = dict(panel_sha256=digest(destination), prior_panel_sha256=source_meta["sha256"], sources=pins,
                rows=total, origins=len(available_origins), coverage_dates=sorted(available_origins),
                regular=regular, special=sorted(set(slate)&special), calendar=slate, events=counts,
                raw_filtered=invalid, ambiguous_raw_rows=duplicates,
                original_release_clock_verified=False, tick_vintage_verified=False,
                excluded_after=plan["cutoff"], bytes=destination.stat().st_size)
    write_json(root / "dataset_manifest.json", info)
    return info


def allowed_days(regular, window, horizon, embargo):
    day = np.asarray(regular, dtype=str)
    begin = np.searchsorted(day, window[0])
    end = np.searchsorted(day, window[1]) - horizon - embargo
    return day[begin:max(begin, end)].tolist()


def partition(root, dates):
    panel = root / "opportunity_panel.parquet"
    if not dates:
        raise ValueError("Empty purged date window")
    frame = pd.read_parquet(panel, filters=[("session", ">=", dates[0]), ("session", "<=", dates[-1])])
    if frame.empty or frame.duplicated([*KEY, "policy"]).any():
        raise ValueError("Empty or repeated research cohort")
    return frame


def policy_paths(origin, paths, regular, blocked, policies, tick=.05):
    """Reuse a single verified path cube for multiple policies at one decision time."""
    if origin.session.nunique() != 1 or origin.duplicated(KEY).any() or len(paths) != len(origin):
        raise ValueError("Expected unique keys for a single origin")
    slot = regular.index(origin.session.iloc[0])
    gap = np.minimum(.035, 1.5*np.maximum(-origin.negative_volatility20.to_numpy(), .002))
    for spec in policies:
        h = spec["horizon"]
        if slot+h >= len(regular) or len(blocked) < h:
            raise ValueError("Incomplete policy horizon")
        down, up = policy_distances(origin, spec)
        labels = label_paths(paths, origin.origin_close.to_numpy(), down, up, h,
                             gap=gap, tick=tick, blocked=blocked)
        labels.index = origin.index
        yield labels.assign(policy=spec["id"], horizon=h, stop_pct=down, target_pct=up,
                            entry_session=regular[slot+1], planned_end=regular[slot+h],
                            crosses_special=bool(np.any(blocked[:h])))


INTELLIGENCE = ("overnight_share", "turnover_pressure", "extreme_open_rate")


def intelligence_features(panel, high, low, origin, *, observed_at=None, decision_at=None,
                          retrospective=False):
    """Attach 20-session inputs. observed_at is the latest receipt for the entire input window.

    Overnight share is the signed gap/session contrast scaled by total absolute moves.
    Turnover pressure is a close-location proxy, not evidence of investor identity.
    Unclocked historical data is only available in explicit retrospective mode.
    """
    if origin.empty or origin.session.nunique(dropna=False) != 1 or origin.duplicated(KEY).any():
        raise ValueError("Expected unique keys at one origin")
    day = origin.session.iloc[0]
    end = panel.slate.index(day)+1
    if end < 21:
        raise ValueError("Insufficient exchange sessions")
    if not retrospective or observed_at is not None or decision_at is not None:
        if observed_at is None or decision_at is None:
            raise ValueError("Both observation and decision clocks are required")
        observed, decision = pd.Timestamp(observed_at), pd.Timestamp(decision_at)
        close = pd.Timestamp(day, tz="Asia/Kolkata")+pd.Timedelta(hours=15, minutes=30)
        if (observed.tzinfo is None or decision.tzinfo is None or not close <= observed <= decision):
            raise ValueError("Unverified observation clock or late source")
    ids = panel.keys.get_indexer(pd.MultiIndex.from_frame(origin[IDENTITY]))
    if (ids < 0).any() or not np.allclose(panel.c[end-1,ids],origin.origin_close,rtol=0,atol=1e-8):
        raise ValueError("Origin identity or close mismatch")
    window = slice(end-20, end)
    o, c, h, l, v = (a[window,ids] for a in (panel.o, panel.c, high, low, panel.v))
    prev = panel.c[end-21:end-1,ids]
    valid = (panel.boundary[window,ids] & np.isfinite(o+c+h+l+v+prev)
             & (prev>0) & (l>0) & (v>0) & (h>=np.maximum(o,c)) & (l<=np.minimum(o,c))).all(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap, session = np.log(o/prev), np.log(c/o)
        split = (gap-session).sum(0)/(abs(gap)+abs(session)).sum(0)
        # Only excess traded value in the last five sessions contributes.
        value = c*v
        base = value[:-5].mean(0)
        surprise = np.maximum(value[-5:]-base,0)/(value[-5:]+base)
        width = (h-l)[-5:]
        location = np.divide((2*c-h-l)[-5:],width,out=np.zeros_like(surprise),where=width>0)
        pressure = (surprise*location).mean(0)
        # Flat bars supply no evidence about the opening print's location.
        extreme = (((o==h)|(o==l)) & (h>l)).sum(0)/(h>l).sum(0)
    values = np.column_stack((split,pressure,extreme))
    values[~valid] = np.nan
    values[~np.isfinite(values)] = np.nan
    result = origin.copy()
    result[list(INTELLIGENCE)] = values
    return result

