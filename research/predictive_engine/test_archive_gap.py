from dataset import add_archive_gap


def test_truncated_tranche_restores_missing_expected_sessions_without_holiday():
    dates = ["2020-12-31", "2021-02-16"]
    fixed = add_archive_gap(dates)
    assert fixed[:3] == ["2020-12-31", "2021-01-01", "2021-01-04"]
    assert fixed[-2:] == ["2021-02-15", "2021-02-16"]
    assert "2021-01-26" not in fixed
    assert len(fixed) == 33

