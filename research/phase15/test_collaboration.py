from datetime import datetime, timedelta, timezone
import unittest

import numpy as np

try:
    from collaboration import combine, critic, historical_weights
except ModuleNotFoundError as error:
    if error.name != 'collaboration':
        raise
    combine = critic = historical_weights = None


class CollaborationTests(unittest.TestCase):
    def test_rank_rescaling_and_ties(self):
        self.assertIsNotNone(combine, 'collaboration is required')
        result = combine([[1,20],[2,20],[3,50]],'ranking')
        np.testing.assert_allclose(result['rank_percentile'], [5/12,7/12,1])

    def test_agreement_never_fills_missing_prediction(self):
        self.assertIsNotNone(combine, 'collaboration is required')
        result = combine([[.6,.7],[.6,.4],[.6,np.nan]],'probability')
        self.assertAlmostEqual(result['selective'][0],.65)
        self.assertTrue(np.isnan(result['selective'][1:]).all())
        self.assertTrue(np.isnan(result['equal_weight'][2]))
        self.assertTrue(np.isnan(result['equal_weight'][1]) or result['equal_weight'][1]==.5)

    def test_reject_stale_incompatible_and_extreme(self):
        self.assertIsNotNone(critic, 'collaboration is required')
        self.assertEqual(critic([.65,.8], 'probability', match=False)[0],'reject')
        self.assertEqual(critic([.65,.8], 'probability', stale=True)[0],'abstain')
        self.assertEqual(critic([1.1,.8], 'probability')[0],'reject')
        self.assertEqual(critic([1,.8], 'probability')[0],'abstain')
        self.assertEqual(critic([.65,.8], 'probability', calibrated=False)[0],'abstain')
        self.assertEqual(critic([.65,.8], 'probability', out_of_distribution=True)[0],'abstain')
        self.assertEqual(critic([.65,.8], 'probability', weights=[-1,2])[0],'reject')
        self.assertEqual(critic([.51,.88], 'probability')[0],'abstain')
        self.assertEqual(critic([.65,.66], 'probability', verified_history=False)[0],'abstain')
        self.assertEqual(critic([.65,.66], 'probability')[0],'accept')

    def test_maturity_future_and_duplicate_history(self):
        self.assertIsNotNone(historical_weights, 'collaboration is required')
        cutoff = datetime(2026,12,7,3,30,tzinfo=timezone.utc)
        history=[]
        for offset in range(2,22):
            origin=cutoff-timedelta(days=offset)
            history.append((origin,origin+timedelta(days=1),True,[.1,.3]))
        future=(cutoff-timedelta(days=1),cutoff+timedelta(seconds=1),True,[1,0])
        invalid=(cutoff-timedelta(days=40),cutoff-timedelta(days=38),False,[1,0])
        weights,n = historical_weights(history+[future,invalid],cutoff,2)
        self.assertEqual(n,20)
        np.testing.assert_allclose(weights,[.625,.375])
        weights,n = historical_weights(history[:1]*25,cutoff,2)
        self.assertEqual(n,1)
        np.testing.assert_allclose(weights,[.5,.5])

    def test_duplicate_instrument_key_fails_closed(self):
        from collaboration import validate_cohort
        good=[('NSE','INE123','ABC','EQ')]
        validate_cohort(good)
        with self.assertRaises(ValueError):
            validate_cohort(good*2)
        with self.assertRaises(ValueError):
            validate_cohort([('NSE','','ABC','EQ')])

    def test_batch_contract_aligns_keys_and_rejects_incompatible_horizon(self):
        from collaboration import ModelBatch, align_batches
        import pandas as pd
        keys=pd.MultiIndex.from_tuples([('NSE','INE123','ABC','EQ'),('NSE','INE456','XYZ','EQ')])
        origin=datetime(2026,12,7,3,30,tzinfo=timezone.utc)
        valid=(origin.date(),origin.date()+timedelta(days=1),1,'open_to_close','return')
        first=ModelBatch('first',valid,pd.Series([.1,.2],index=keys),'a'*64,origin)
        second=ModelBatch('second',valid,pd.Series([.4],index=keys[1:]),'b'*64,origin)
        aligned=align_batches(keys,[first,second],valid,origin)
        self.assertAlmostEqual(aligned[1,1],.4)
        self.assertTrue(np.isnan(aligned[0,1]))
        shorter=ModelBatch('second',(*valid[:2],3,*valid[3:]),second.values,'b'*64,origin)
        with self.assertRaises(ValueError):
            align_batches(keys,[first,shorter],valid,origin)
        late=ModelBatch('second',valid,second.values,'b'*64,origin+timedelta(seconds=1))
        with self.assertRaises(ValueError):
            align_batches(keys,[first,late],valid,origin)


if __name__ == '__main__':
    unittest.main()
