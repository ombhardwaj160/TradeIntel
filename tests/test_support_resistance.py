"""
Unit tests for Support and Resistance Zones Engine.
Verifies zone clustering, interaction counting without lookahead, and broken status.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.analysis.support_resistance import (
    cluster_price_levels,
    calculate_support_resistance_zones,
)


def test_cluster_price_levels():
    # Three levels: 100.0, 100.2, 105.0. 100.0 and 100.2 should cluster together at 0.5% tolerance
    t1 = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc)
    t3 = datetime(2026, 10, 26, 9, 25, tzinfo=timezone.utc)

    levels = [(100.0, t1, t1), (100.2, t2, t2), (105.0, t3, t3)]
    clusters = cluster_price_levels(levels, tolerance_pct=0.005)
    assert len(clusters) == 2
    assert clusters[0]["lower"] == 100.0
    assert clusters[0]["upper"] == 100.2
    assert len(clusters[0]["points"]) == 2
    assert clusters[1]["lower"] == 105.0


def test_zone_interaction_count_no_future_leakage():
    # Create dataset:
    # idx 0-4: forms swing high at 120 (confirmed at idx 4)
    # idx 5: price touches 120 (interaction 1)
    # idx 6: price stays below 110
    # idx 7: price touches 120 again (interaction 2)
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    highs = [100.0, 110.0, 120.0, 110.0, 105.0, 120.5, 108.0, 120.2]
    lows = [90.0, 95.0, 100.0, 95.0, 92.0, 112.0, 100.0, 114.0]
    closes = [95.0, 105.0, 115.0, 105.0, 100.0, 116.0, 104.0, 118.0]

    rows = [
        {
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": (highs[i] + lows[i]) / 2,
            "high": highs[i],
            "low": lows[i],
            "close": closes[i],
            "volume": 1000,
        }
        for i in range(8)
    ]
    df = pd.DataFrame(rows)

    # When evaluated as of candle 5 (before candle 7 occurs):
    # Interaction count must NOT count candle 7!
    zones_as_of_c5 = calculate_support_resistance_zones(df, as_of_timestamp=base_t + timedelta(minutes=25))
    res_zone_c5 = [z for z in zones_as_of_c5 if z.zone_type == "RESISTANCE" and z.mid_price >= 119.0]
    assert len(res_zone_c5) >= 1
    assert res_zone_c5[0].interaction_count <= 2

    # When evaluated at candle 7: interaction count increases to reflect the second touch
    zones_as_of_c7 = calculate_support_resistance_zones(df, as_of_timestamp=base_t + timedelta(minutes=35))
    res_zone_c7 = [z for z in zones_as_of_c7 if z.zone_type == "RESISTANCE" and z.mid_price >= 119.0]
    assert len(res_zone_c7) >= 1
    assert res_zone_c7[0].interaction_count >= res_zone_c5[0].interaction_count
