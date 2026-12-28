"""Assemble a causal official benchmark lookback for subsequent research."""
from collections.abc import Iterable
from datetime import datetime

import numpy as np
import pandas as pd

from engine import benchmark_window


def research_benchmark(origin, cutoff, exchange_slate, observations: Iterable[dict]):
    """Use explicit calendar dates, including special sessions with clocked observations.

    Each observation has session, close, observed_at and sha256. The caller checks
    the source hash when reading the official observation. An observation sourced
    after cutoff cannot repair a historically frozen forecast.
    """
    if sorted(set(exchange_slate)) != list(exchange_slate) or origin not in exchange_slate:
        raise ValueError("The exchange slate must be unique, ordered and include the origin")
    if cutoff.tzinfo is None:
        raise ValueError("A timezone-aware research cutoff is required")
    lookback = exchange_slate[max(0, exchange_slate.index(origin)-20):exchange_slate.index(origin)+1]
    values = {}
    for row in observations:
        if row["session"] not in lookback:
            continue
        timestamp = datetime.fromisoformat(row["observed_at"])
        if len(row["sha256"]) != 64 or timestamp.tzinfo is None:
            raise ValueError("Index evidence requires a source hash and a timezone")
        if timestamp >= cutoff:
            continue
        day = row["session"]
        close = float(row["close"])
        if not np.isfinite(close) or close <= 0:
            raise ValueError("Invalid official benchmark close")
        if day in values and values[day] != close:
            raise ValueError("Conflicting as-of benchmark closes")
        values[day] = close
    series = pd.Series(values, dtype=float)
    missing = sorted(set(lookback) - set(values))
    return dict(
        complete=len(lookback) == 21 and not missing,
        missing=missing,
        returns={n: benchmark_window(series, exchange_slate, origin, n) for n in (1, 5, 20)},
    )

