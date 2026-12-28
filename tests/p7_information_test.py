"""Point-in-time regressions for Stage B data adapters and intraday features."""

from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import json
import sqlite3
import tempfile
import time
import unittest

import pandas as pd

from src.intelligence.p7_information import collect, IST, regime
from src.intelligence.p7_information_intraday import calculate, event_study
from src.intelligence.p7_information_sources import global_context


DAY = "2026-12-02"
PREOPEN = "2026-12-02T03:45:00+00:00"
AFTER = "2026-12-02T14:08:42+00:00"
ROOT_SOURCE = "https://nsearchives.nseindia.com/"


class PointInTimeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "phase4/intake"
        self.folder.mkdir(parents=True)
        self.db = self.folder / "snapshots.sqlite3"
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("CREATE TABLE snapshots(id TEXT PRIMARY KEY,body TEXT NOT NULL)")

    def snapshot(self, kind, raw, day, observed):
        content = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
        digest = hashlib.sha256(content).hexdigest()
        path = self.folder / (digest + ".bin")
        path.write_bytes(content)
        record = dict(path=str(path), sha256=digest, source=ROOT_SOURCE, kind=kind,
                      first_observed_at=observed, report_date=day)
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("INSERT INTO snapshots VALUES(?,?)", (digest, json.dumps(record)))

    def test_dated_delivery_and_source_observation_gate(self):
        header = b"SYMBOL,SERIES,DATE1,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,PREV_CLOSE,TTL_TRD_QNTY,DELIV_PER,DELIV_QTY,TURNOVER_LACS\n"
        self.snapshot("daily_bhavcopy_delivery", header + b"EXAMPLE,EQ,02-Dec-2026,102,105,100,104,100,100,50,50,1\n",
                      DAY, "2026-12-02T11:30:00+00:00")
        self.snapshot("daily_bhavcopy_delivery", header + b"EXAMPLE,EQ,01-Dec-2026,101,104,100,102,100,100,50,50,1\n",
                      "2026-12-01", "2026-12-01T11:30:00+00:00")
        post = collect(self.root, DAY, cutoff=AFTER)
        self.assertEqual(post["price_session"], DAY)
        self.assertEqual(post["stocks"]["NSE:EXAMPLE"]["delivery_quantity"], 50)
        self.assertAlmostEqual(post["stocks"]["NSE:EXAMPLE"]["return_1d"], .04)
        self.assertEqual(post["stocks"]["NSE:EXAMPLE"]["turnover_inr"], 100_000)
        pre = collect(self.root, DAY, cutoff=AFTER, mode="premarket")
        self.assertEqual(pre["cutoff"], PREOPEN)
        self.assertEqual(pre["price_session"], "2026-12-01")
        self.assertAlmostEqual(pre["stocks"]["NSE:EXAMPLE"]["return_1d"], .02)
        self.assertEqual(pre["market"]["regime"], "uncertain")
        json.dumps(pre, allow_nan=False)

    def test_duplicate_announcements_and_publication_only_is_insufficient(self):
        event = dict(symbol="EXAMPLE", exchdisstime="01-Dec-2026 17:00:00",
                     desc="Financial results and dividend", seq_id="123")
        self.snapshot("daily_announcements", [event], DAY, "2026-12-02T05:00:00+00:00")
        self.snapshot("daily_announcements", [event, dict(event)], DAY, "2026-12-02T14:00:00+00:00")
        self.assertEqual(collect(self.root, DAY, cutoff=PREOPEN, mode="premarket")["events"], [])
        rows = collect(self.root, DAY, cutoff=AFTER)["events"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]["categories"]), {"financial_results", "dividend"})
        self.assertTrue(rows[0]["verified_publication"])
        self.assertEqual(rows[0]["available_at"], "2026-12-02T05:00:00+00:00")
        self.assertEqual(rows[0]["instrument"], "NSE:EXAMPLE")
        self.assertIsNone(rows[0]["earnings_surprise"])

    def test_collect_honors_monotonic_deadline(self):
        with self.assertRaises(TimeoutError):
            collect(self.root, DAY, cutoff=AFTER, deadline=time.monotonic() - 1)

    def test_foreign_bars_need_local_close_timestamp(self):
        from src.intelligence.p7_information import timestamp
        known = timestamp("2026-12-02T14:00:00+00:00")
        bars = pd.DataFrame({
            "timestamp": ["2026-11-30T21:30:00Z", "2026-12-01T21:30:00Z", "2026-12-02T05:00:00Z"],
            "close": [100, 110, 200],
        })
        version = {"observed_at": "2026-12-02T13:50:00Z", "source": "https://finance.yahoo.com"}
        global_ = global_context(self.root, {("GLOBAL:SP500", "1d"): version}, known, {"indices": {}},
                                 timestamp, lambda *_: bars.copy())
        self.assertEqual(global_["SP500"]["value"], 110)
        self.assertAlmostEqual(global_["SP500"]["return_1d"], .1)
        self.assertEqual(global_["SP500"]["available_at"], "2026-12-02T13:50:00+00:00")

    def test_holiday_calendar_version_is_known(self):
        p = self.root / "daily/calendar"
        p.mkdir(parents=True)
        p.joinpath("latest.json").write_text(json.dumps(
            dict(fetched_at="2026-12-02T05:00:00+00:00", years=[2026], holidays=[DAY])), encoding="utf-8")
        self.assertEqual(collect(self.root, DAY, cutoff=PREOPEN, mode="premarket")["source_health"]["calendar"]["status"],
                         "calendar_unavailable_as_of_cutoff")
        self.assertEqual(collect(self.root, DAY, cutoff=AFTER)["source_health"]["calendar"]["status"], "holiday")


class IntradayTest(unittest.TestCase):
    def test_closed_bars_only_and_next_executable_bar(self):
        opening = datetime(2026, 12, 2, 9, 15, tzinfo=IST)
        starts = [opening + timedelta(minutes=5 * i) for i in range(7)]
        bars = pd.DataFrame(dict(timestamp=starts, open=[100]*7, high=[102]*6+[200],
                                 low=[99]*7, close=[101]*6+[180], volume=[10]*7))
        snapshot = calculate(bars, DAY, opening + timedelta(minutes=30), 99)
        self.assertEqual(snapshot["status"], "available")
        self.assertEqual(snapshot["opening_range_high"], 102)
        self.assertEqual(snapshot["cumulative_volume"], 60)
        self.assertEqual(snapshot["entry_at"], "2026-12-02T09:50:00+05:30")
        self.assertTrue(snapshot["gap_continuation"])
        self.assertIsNone(snapshot["relative_intraday_volume"])
        self.assertEqual(calculate(bars.drop(index=1), DAY, opening + timedelta(minutes=30))["status"],
                         "missing_stale_or_duplicate_bars")

    def test_event_study_deduplicates_and_clusters_market_dates(self):
        def event(k, symbol):
            return dict(id=k, instrument=symbol, categories=["financial_results"], verified_publication=True,
                        available_at="2026-12-01T11:00:00+00:00")
        def outcome(symbol, ret):
            return dict(instrument=symbol, officially_verified=True, entry_at="2026-12-02T04:00:00+00:00",
                        exit_at="2026-12-02T10:00:00+00:00", verified_at=AFTER,
                        stock_return=ret, benchmark_return=0)
        a, b, c = event("a", "NSE:A"), event("b", "NSE:A"), event("c", "NSE:B")
        study = event_study([a, a, b, c], {"a": outcome("NSE:A", 0), "b": outcome("NSE:A", .4),
                                          "c": outcome("NSE:B", .6)}, evaluated_at=AFTER)
        row = study["financial_results"]
        self.assertEqual(row["trading_dates"], 1)
        self.assertEqual(row["status"], "insufficient_independent_dates")
        self.assertAlmostEqual(row["mean_date_relative_return"], .4)

    def test_regime_has_fixed_named_states(self):
        for expected, momentum, breadth, vol in [
            ("bullish", .04, .70, .10), ("bearish", -.04, .30, .10),
            ("high_volatility", -.04, .30, .20), ("sideways", .001, .50, .10),
            ("uncertain", .06, .51, .10),
        ]:
            self.assertEqual(regime(dict(return_coverage=100, above_ma20_coverage=100, above_ma20_share=breadth),
                                    dict(return_20d=momentum, realized_vol20=vol, realized_vol60=.10)), expected)


if __name__ == "__main__":
    unittest.main()
