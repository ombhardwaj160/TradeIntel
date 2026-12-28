import numpy as np
import pandas as pd
import pytest

from engine import benchmark_window, chronological_mask, matched_curve, select_fraction


def test_benchmark_counts_special_and_rejects_a_missing_print():
    closes = pd.Series([100., 101., 103., 104.], index=["2026-11-06", "2026-11-08", "2026-11-09", "2026-11-10"])
    assert benchmark_window(closes, list(closes.index), "2026-11-09", 2) == pytest.approx(.03)
    assert np.isnan(benchmark_window(closes.drop("2026-11-08"), list(closes.index), "2026-11-09", 2))


def test_split_purges_label_end_and_embargoes_next_origin():
    dates = ["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06", "2022-01-07"]
    assert chronological_mask(pd.Series(dates[:-1]), pd.Series(dates[1:]), dates, dates[0], dates[-1], 1).tolist() == [True, True, False, False]


def test_selected_baselines_use_identical_rows_and_keep_empty_origins():
    frame = pd.DataFrame(dict(session=["a", "a", "b", "b"], isin=["1", "2", "1", "2"],
                              actual=[True, False, np.nan, False], p=[.99, .51, .98, .51],
                              eligible=[True, True, True, False], control=[True, True, False, False]))
    selected = select_fraction(frame, "p", .5)
    assert selected.tolist() == [True, False, True, False]
    row = matched_curve(frame, "p", .5)
    assert row["issued"] == 2
    assert row["scored"] == 1
    assert row["issued_coverage"] == .5
    assert row["resolved_coverage"] == .25
    assert row["controls"]["always_up"]["paired_gain"] == 0
    assert row["controls"]["always_not_up"]["paired_gain"] == 1


def test_no_score_on_zero_signal_date():
    frame = pd.DataFrame(dict(session=["a"], isin=["1"], actual=[True], p=[.99],
                              eligible=[False], control=[True]))
    row = matched_curve(frame, "p", 1.)
    assert row["issued"] == 0
    assert row["controls"]["always_up"]["accuracy"] is None

