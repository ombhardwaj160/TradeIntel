"""
Deterministic Candlestick Pattern Recognition Engine.
Calculates geometry, wicks, ratios, and detects classic price action patterns.
Zero lookahead bias: operates only on closed candles.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class CandlePatternMatch(BaseModel):
    timestamp: datetime
    pattern_name: str
    direction: str  # BULLISH, BEARISH, NEUTRAL
    relevant_price: float
    is_confirmed: bool = True
    supporting_evidence: str
    metrics: Dict[str, float] = Field(default_factory=dict)


def calculate_candle_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes body size, upper/lower wicks, range, and ratios for every candle.
    Safely handles zero-range candles without division-by-zero.
    Immutability guarantee: returns a new DataFrame copy.
    """
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        if col not in out.columns:
            raise ValueError(f"Missing price column: {col}")

    o = out["open"]
    h = out["high"]
    l = out["low"]
    c = out["close"]

    body_top = np.maximum(o, c)
    body_bottom = np.minimum(o, c)

    out["body_size"] = (c - o).abs()
    out["total_range"] = h - l
    out["upper_wick"] = h - body_top
    out["lower_wick"] = body_bottom - l

    # Zero range safeguard
    safe_range = out["total_range"].replace(0.0, np.nan)
    out["body_to_range_ratio"] = (out["body_size"] / safe_range).fillna(0.0)
    out["close_position"] = ((c - l) / safe_range).fillna(0.5)

    out["is_bullish"] = c > o
    out["is_bearish"] = c < o
    out["is_doji"] = (out["body_to_range_ratio"] <= 0.10) & (out["total_range"] > 0)

    return out


def detect_candle_patterns(df: pd.DataFrame) -> List[CandlePatternMatch]:
    """
    Scans OHLCV DataFrame and returns structured pattern matches.
    Only evaluates closed candles.
    """
    if df.empty or len(df) < 2:
        return []

    geo = calculate_candle_geometry(df)
    matches: List[CandlePatternMatch] = []

    for i in range(1, len(geo)):
        curr = geo.iloc[i]
        prev = geo.iloc[i - 1]
        ts = curr["timestamp"] if "timestamp" in curr else datetime.fromtimestamp(i)
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()

        tot_rng = float(curr["total_range"])
        body = float(curr["body_size"])
        u_wick = float(curr["upper_wick"])
        l_wick = float(curr["lower_wick"])
        c_pos = float(curr["close_position"])
        b_ratio = float(curr["body_to_range_ratio"])

        metrics = {
            "body_size": body,
            "total_range": tot_rng,
            "upper_wick": u_wick,
            "lower_wick": l_wick,
            "close_position": c_pos,
            "body_to_range_ratio": b_ratio,
        }

        if tot_rng <= 0:
            continue

        # 1. Doji
        if b_ratio <= 0.10:
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="DOJI",
                    direction="NEUTRAL",
                    relevant_price=float(curr["close"]),
                    supporting_evidence=f"Candle body represents only {b_ratio*100:.1f}% of total range (indecision).",
                    metrics=metrics,
                )
            )

        # 2. Hammer (Bullish Rejection)
        # Small body in upper 35% of range, lower wick at least 2x body, upper wick <= 15% range
        if (
            l_wick >= 2.0 * body
            and u_wick <= 0.15 * tot_rng
            and c_pos >= 0.60
            and b_ratio <= 0.35
        ):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="HAMMER",
                    direction="BULLISH",
                    relevant_price=float(curr["low"]),
                    supporting_evidence="Strong lower shadow with close near high, indicating rejection of lower prices.",
                    metrics=metrics,
                )
            )

        # 3. Shooting Star (Bearish Rejection)
        # Small body in lower 35% of range, upper wick at least 2x body, lower wick <= 15% range
        if (
            u_wick >= 2.0 * body
            and l_wick <= 0.15 * tot_rng
            and c_pos <= 0.40
            and b_ratio <= 0.35
        ):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="SHOOTING_STAR",
                    direction="BEARISH",
                    relevant_price=float(curr["high"]),
                    supporting_evidence="Long upper shadow with close near low, indicating rejection of higher prices.",
                    metrics=metrics,
                )
            )

        # 4. Bullish Engulfing
        # Previous candle bearish, current candle bullish, current body fully envelops previous body
        if (
            prev["is_bearish"]
            and curr["is_bullish"]
            and float(curr["open"]) <= float(prev["close"])
            and float(curr["close"]) >= float(prev["open"])
            and body > float(prev["body_size"])
        ):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="BULLISH_ENGULFING",
                    direction="BULLISH",
                    relevant_price=float(curr["low"]),
                    supporting_evidence="Bullish real body completely engulfs previous bearish candle body.",
                    metrics=metrics,
                )
            )

        # 5. Bearish Engulfing
        # Previous candle bullish, current candle bearish, current body fully envelops previous body
        if (
            prev["is_bullish"]
            and curr["is_bearish"]
            and float(curr["open"]) >= float(prev["close"])
            and float(curr["close"]) <= float(prev["open"])
            and body > float(prev["body_size"])
        ):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="BEARISH_ENGULFING",
                    direction="BEARISH",
                    relevant_price=float(curr["high"]),
                    supporting_evidence="Bearish real body completely engulfs previous bullish candle body.",
                    metrics=metrics,
                )
            )

        # 6. Inside Bar
        if float(curr["high"]) <= float(prev["high"]) and float(curr["low"]) >= float(prev["low"]):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="INSIDE_BAR",
                    direction="NEUTRAL",
                    relevant_price=float(curr["close"]),
                    supporting_evidence="Current candle is fully contained within high and low of preceding candle (compression).",
                    metrics=metrics,
                )
            )

        # 7. Outside Bar
        if float(curr["high"]) > float(prev["high"]) and float(curr["low"]) < float(prev["low"]):
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="OUTSIDE_BAR",
                    direction="BULLISH" if curr["is_bullish"] else "BEARISH",
                    relevant_price=float(curr["close"]),
                    supporting_evidence="Current candle range extends both above and below preceding candle (expansion).",
                    metrics=metrics,
                )
            )

        # 8. Strong Bullish Candle
        if b_ratio >= 0.70 and curr["is_bullish"]:
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="STRONG_BULLISH",
                    direction="BULLISH",
                    relevant_price=float(curr["close"]),
                    supporting_evidence=f"Solid bullish expansion with real body occupying {b_ratio*100:.1f}% of range.",
                    metrics=metrics,
                )
            )

        # 9. Strong Bearish Candle
        if b_ratio >= 0.70 and curr["is_bearish"]:
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="STRONG_BEARISH",
                    direction="BEARISH",
                    relevant_price=float(curr["close"]),
                    supporting_evidence=f"Solid bearish expansion with real body occupying {b_ratio*100:.1f}% of range.",
                    metrics=metrics,
                )
            )

        # 10. Long Upper-Wick Rejection
        if u_wick >= 0.50 * tot_rng and u_wick >= 2.0 * body:
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="UPPER_WICK_REJECTION",
                    direction="BEARISH",
                    relevant_price=float(curr["high"]),
                    supporting_evidence=f"Upper shadow accounts for {u_wick/tot_rng*100:.1f}% of total range (supply reaction).",
                    metrics=metrics,
                )
            )

        # 11. Long Lower-Wick Rejection
        if l_wick >= 0.50 * tot_rng and l_wick >= 2.0 * body:
            matches.append(
                CandlePatternMatch(
                    timestamp=ts,
                    pattern_name="LOWER_WICK_REJECTION",
                    direction="BULLISH",
                    relevant_price=float(curr["low"]),
                    supporting_evidence=f"Lower shadow accounts for {l_wick/tot_rng*100:.1f}% of total range (demand reaction).",
                    metrics=metrics,
                )
            )

    return matches
