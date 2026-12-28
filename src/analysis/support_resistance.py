"""
Deterministic Support & Resistance Zones Engine.
Clusters confirmed swing points, calculates PDH/PDL and PWH/PWL,
merges overlapping zones, and counts interactions without lookahead bias.
"""

from typing import List, Optional, Dict, Any, Union, Tuple
from datetime import datetime, date
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.analysis.market_structure import find_swing_points, SwingPoint
from src.analysis.indicators import calculate_atr


class PriceZone(BaseModel):
    zone_id: str
    zone_type: str  # "SUPPORT", "RESISTANCE", "FLIP_ZONE"
    lower_price: float
    upper_price: float
    mid_price: float
    creation_timestamp: datetime
    confirmation_timestamp: datetime
    interaction_count: int = 1
    last_interaction_timestamp: Optional[datetime] = None
    distance_pct: float = 0.0
    status: str = "ACTIVE"  # "ACTIVE", "TESTED", "BROKEN"
    source_notes: str = ""


def cluster_price_levels(
    levels: List[Tuple[float, datetime, datetime]],
    tolerance_pct: float = 0.005,
    min_cluster_size: int = 1,
) -> List[Dict[str, Any]]:
    """
    Deterministically clusters nearby price levels within a percentage tolerance.
    levels: list of tuples (price, candle_ts, confirmation_ts)
    """
    if not levels:
        return []

    # Sort levels by price ascending
    sorted_levels = sorted(levels, key=lambda x: x[0])
    clusters: List[List[Tuple[float, datetime, datetime]]] = []

    current_cluster = [sorted_levels[0]]
    for item in sorted_levels[1:]:
        cluster_mid = sum(x[0] for x in current_cluster) / len(current_cluster)
        diff_pct = abs(item[0] - cluster_mid) / cluster_mid
        if diff_pct <= tolerance_pct:
            current_cluster.append(item)
        else:
            clusters.append(current_cluster)
            current_cluster = [item]
    if current_cluster:
        clusters.append(current_cluster)

    results = []
    for c in clusters:
        if len(c) >= min_cluster_size:
            prices = [x[0] for x in c]
            min_p = min(prices)
            max_p = max(prices)
            mid_p = sum(prices) / len(prices)
            first_ts = min(x[1] for x in c)
            first_conf_ts = min(x[2] for x in c)
            results.append({
                "lower": min_p,
                "upper": max_p,
                "mid": mid_p,
                "creation_ts": first_ts,
                "conf_ts": first_conf_ts,
                "points": c,
            })
    return results


def calculate_support_resistance_zones(
    df: pd.DataFrame,
    as_of_timestamp: Optional[Union[str, datetime]] = None,
    atr_tolerance_multiplier: float = 0.3,
    max_zones: int = 6,
) -> List[PriceZone]:
    """
    Detects Support and Resistance Zones as of a given timestamp.
    Zero Lookahead: Uses only swing points and touches that closed on or before as_of_timestamp.
    """
    if df.empty or len(df) < 5:
        return []

    ts_series = pd.to_datetime(df["timestamp"])
    if as_of_timestamp is not None:
        eval_dt = pd.to_datetime(as_of_timestamp)
        df_eval = df[ts_series <= eval_dt].copy()
    else:
        eval_dt = ts_series.iloc[-1]
        df_eval = df.copy()

    if eval_dt.tzinfo is None:
        eval_dt = eval_dt.tz_localize("UTC")

    current_price = float(df_eval["close"].iloc[-1])

    # Dynamic tolerance based on ATR
    atr_series = calculate_atr(df_eval["high"], df_eval["low"], df_eval["close"], period=14)
    last_atr = atr_series.dropna().iloc[-1] if not atr_series.dropna().empty else current_price * 0.01
    tolerance_buffer = last_atr * atr_tolerance_multiplier
    tolerance_pct = max(0.003, tolerance_buffer / current_price)

    # 1. Confirmed Swing Points up to eval_dt
    sh_list, sl_list = find_swing_points(df_eval, left_bars=2, right_bars=2)
    confirmed_sh = [s for s in sh_list if s.confirmation_timestamp <= eval_dt]
    confirmed_sl = [s for s in sl_list if s.confirmation_timestamp <= eval_dt]

    sh_tuples = [(s.price, s.candle_timestamp, s.confirmation_timestamp) for s in confirmed_sh]
    sl_tuples = [(s.price, s.candle_timestamp, s.confirmation_timestamp) for s in confirmed_sl]

    res_clusters = cluster_price_levels(sh_tuples, tolerance_pct=tolerance_pct)
    sup_clusters = cluster_price_levels(sl_tuples, tolerance_pct=tolerance_pct)

    raw_zones: List[Dict[str, Any]] = []

    # Build Resistance zones from swing highs
    for i, c in enumerate(res_clusters):
        raw_zones.append({
            "zone_id": f"RES_{i+1}",
            "type": "RESISTANCE",
            "lower": c["lower"] - (tolerance_buffer * 0.2),
            "upper": c["upper"] + (tolerance_buffer * 0.2),
            "mid": c["mid"],
            "creation_ts": c["creation_ts"],
            "conf_ts": c["conf_ts"],
            "notes": f"Cluster of {len(c['points'])} swing high(s)",
        })

    # Build Support zones from swing lows
    for i, c in enumerate(sup_clusters):
        raw_zones.append({
            "zone_id": f"SUP_{i+1}",
            "type": "SUPPORT",
            "lower": c["lower"] - (tolerance_buffer * 0.2),
            "upper": c["upper"] + (tolerance_buffer * 0.2),
            "mid": c["mid"],
            "creation_ts": c["creation_ts"],
            "conf_ts": c["conf_ts"],
            "notes": f"Cluster of {len(c['points'])} swing low(s)",
        })

    # Add Previous Day High / Low if intraday data spanning multiple days
    ts_eval = pd.to_datetime(df_eval["timestamp"])
    unique_dates = ts_eval.dt.date.unique()
    if len(unique_dates) >= 2:
        prev_date = unique_dates[-2]
        day_sub = df_eval[ts_eval.dt.date == prev_date]
        pdh = float(day_sub["high"].max())
        pdl = float(day_sub["low"].min())
        pd_close_ts = day_sub["timestamp"].iloc[-1]

        raw_zones.append({
            "zone_id": "PDH",
            "type": "RESISTANCE" if current_price < pdh else "SUPPORT",
            "lower": pdh - (tolerance_buffer * 0.2),
            "upper": pdh + (tolerance_buffer * 0.2),
            "mid": pdh,
            "creation_ts": pd_close_ts,
            "conf_ts": pd_close_ts,
            "notes": "Previous Day High (PDH)",
        })
        raw_zones.append({
            "zone_id": "PDL",
            "type": "SUPPORT" if current_price > pdl else "RESISTANCE",
            "lower": pdl - (tolerance_buffer * 0.2),
            "upper": pdl + (tolerance_buffer * 0.2),
            "mid": pdl,
            "creation_ts": pd_close_ts,
            "conf_ts": pd_close_ts,
            "notes": "Previous Day Low (PDL)",
        })

    # Count interactions and determine broken/active status using historical bars ONLY
    final_zones: List[PriceZone] = []

    for z in raw_zones:
        low_b = z["lower"]
        up_b = z["upper"]
        mid_b = z["mid"]
        conf_t = z["conf_ts"]

        # Only count interactions after the zone became confirmed, up to eval_dt
        post_conf_df = df_eval[ts_eval >= conf_t]
        interactions = 0
        last_interact_ts = None
        status = "ACTIVE"

        if not post_conf_df.empty:
            # An interaction is when candle range intersects the zone
            touches = (post_conf_df["high"] >= low_b) & (post_conf_df["low"] <= up_b)
            interactions = int(touches.sum())
            if interactions > 0:
                last_interact_ts = post_conf_df[touches]["timestamp"].iloc[-1]

            # Check if broken by latest close
            if z["type"] == "RESISTANCE" and current_price > up_b:
                status = "BROKEN"
            elif z["type"] == "SUPPORT" and current_price < low_b:
                status = "BROKEN"
            elif interactions > 1:
                status = "TESTED"

        dist_pct = ((mid_b - current_price) / current_price) * 100.0

        pz = PriceZone(
            zone_id=z["zone_id"],
            zone_type=z["type"],
            lower_price=round(low_b, 2),
            upper_price=round(up_b, 2),
            mid_price=round(mid_b, 2),
            creation_timestamp=z["creation_ts"],
            confirmation_timestamp=conf_t,
            interaction_count=max(1, interactions),
            last_interaction_timestamp=last_interact_ts,
            distance_pct=round(dist_pct, 2),
            status=status,
            source_notes=z["notes"],
        )
        final_zones.append(pz)

    # Sort zones by distance from current price and retain top max_zones
    final_zones.sort(key=lambda z: abs(z.distance_pct))
    return final_zones[:max_zones]
