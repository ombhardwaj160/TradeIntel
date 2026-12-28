"""Focused tests for archival identity, vintage and cutoff gates."""
from datetime import datetime, timedelta, timezone
import tempfile
import unittest
from pathlib import Path

from acquire import admitted, stage_ok
from analyse import classify
from collector import before_cutoff, record_response


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.wall = datetime(2026,12,7,3,20,tzinfo=timezone.utc)
        self.source = 'https://www.nseindia.in/api/corporate-announcements'

    def archive(self, kind='announcement', body=b'first', provider_id='A', clock=None, **kwargs):
        return record_response(self.root, kind=kind, source=kwargs.pop('source',self.source),
                               provider_id=provider_id, body=body,
                               clock=lambda:clock or self.wall, **kwargs)

    def test_replay_keeps_first_receipt_and_does_not_relabel_it(self):
        first = self.archive(published=self.wall-timedelta(minutes=10))
        replay = self.archive(clock=self.wall+timedelta(minutes=20))
        self.assertEqual(first,replay)
        self.assertEqual(len(list((self.root/'receipts').iterdir())),1)
        self.assertEqual(len(list((self.root/'body').iterdir())),1)

    def test_cutoff_requires_both_clocks_and_is_exclusive(self):
        old = self.archive(published=self.wall-timedelta(days=365))
        self.assertFalse(before_cutoff(old,self.wall-timedelta(days=1)))
        self.assertFalse(before_cutoff(old,self.wall))
        self.assertTrue(before_cutoff(old,self.wall+timedelta(minutes=5)))
        self.assertFalse(before_cutoff(dict(old,observed_utc='bad'),self.wall))
        self.assertFalse(before_cutoff(self.archive(provider_id='B'),self.wall+timedelta(minutes=5)))
        self.assertFalse(before_cutoff(old,self.wall.replace(tzinfo=None)))

    def test_correction_links_immutable_predecessor(self):
        first = self.archive()
        with self.assertRaises(FileNotFoundError):
            self.archive(kind='correction',body=b'amended',supersedes='f'*64)
        with self.assertRaises(ValueError):
            self.archive(kind='correction',body=b'amended',supersedes=first['id'],provider_id='B')
        corrected = self.archive(kind='correction',body=b'amended',supersedes=first['id'])
        self.assertNotEqual(corrected['id'],first['id'])
        self.assertEqual(self.archive(),first)

    def test_rejects_untrusted_clock_or_source(self):
        with self.assertRaises(ValueError):
            self.archive(published=self.wall+timedelta(seconds=1))
        with self.assertRaises(ValueError):
            self.archive(source='https://www.nseindia.in.example.org/')


class RecordsTests(unittest.TestCase):
    def test_identity_and_clock_gates(self):
        record = dict(symbol='TST',sm_isin='INE000A01000',
                      exchdisstime='19-Apr-2021 09:03:00',an_dt='19-Apr-2021 09:02:00')
        def valid(raw):
            return admitted(raw,'TST','INE000A01000','2021-04-19','2021-07-30')
        self.assertTrue(valid(record))
        self.assertFalse(valid(dict(record,sm_isin='INE000A01001')))
        self.assertFalse(valid(dict(record,an_dt='19-Apr-2021 09:04:00')))

    def test_identity_quality_vetoes_schema_success(self):
        self.assertTrue(stage_ok([dict(status='available',records=10,admitted=9)]))
        self.assertFalse(stage_ok([dict(status='available',records=10,admitted=8)]))
        self.assertFalse(stage_ok([dict(status='available',records=0,admitted=0)]))

    def test_ambiguous_categories_do_not_assign_direction(self):
        self.assertEqual(classify('Credit rating reaffirmed',''),{})
        self.assertEqual(classify('Corrigendum for order win',''),{})
        self.assertEqual(classify('Financial results','')['post_announcement_drift'],0)
        self.assertEqual(classify('Credit rating downgraded','')['rating_downgrade'],-1)


if __name__ == '__main__':
    unittest.main()
