from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from benchmark import research_benchmark
from economics import OriginSizedReplay
from src.intelligence.p8_portfolio import Order


def test_special_session_used_only_with_evidence_available_at_cutoff():
    slate = list(pd.bdate_range("2026-10-12", "2026-11-09").strftime("%Y-%m-%d"))
    slate.insert(-1, "2026-11-08")
    origin = "2026-11-09"
    cutoff = datetime.fromisoformat("2026-11-10T09:00:00+05:30")
    receipts = [dict(session=day, close=100. + i, observed_at=day+"T18:00:00+05:30", sha256="f"*64)
                for i, day in enumerate(slate)]
    result = research_benchmark(origin, cutoff, slate, receipts)
    assert result["complete"]
    assert result["returns"][1] == pytest.approx(121 / 120 - 1)
    special = next(r for r in receipts if r["session"] == "2026-11-08")
    special["observed_at"] = "2026-11-10T09:00:00+05:30"
    held = research_benchmark(origin, cutoff, slate, receipts)
    assert held["missing"] == ["2026-11-08"]
    assert np.isnan(held["returns"][20])


def test_replay_does_not_increase_quantity_after_a_favorable_open():
    simulator = OriginSizedReplay(1000., None, 0.)
    order = Order("NSE:INE000000000", "unknown", "unknown",
                  datetime.fromisoformat("2022-04-01T18:00:00+05:30"),
                  previous_close=95., stop=88., adv=800000., sigma=.08)
    assert simulator._size(89., order, 200., 10.) == 0
    assert simulator._size(89., order, 200., 10.) <= simulator._size(95., order, 200., 10.)

