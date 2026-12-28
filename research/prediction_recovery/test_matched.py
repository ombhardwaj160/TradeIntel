import unittest
from pathlib import Path
import sys
import pandas as pd
from matched import assess


class MatchedTests(unittest.TestCase):
    def test_challenger_cannot_claim_gain_from_easier_selected_rows(self):
        rows=pd.DataFrame({'session':['a']*4,'actual':[1,1,0,0],
                           'pred':[1,1,1,1],'control':[1,1,1,1]})
        info=assess(rows,[True,True,False,False])
        self.assertEqual(info['coverage'],.5)
        self.assertEqual(info['accuracy'],1)
        self.assertEqual(info['matched_control_accuracy'],1)
        self.assertEqual(info['paired_gain'],0)

    def test_empty_selection_has_no_accuracy_or_fictitious_returns(self):
        rows=pd.DataFrame({'session':['a'],'actual':[1],'pred':[1],'control':[0]})
        info=assess(rows,[False])
        self.assertEqual(info['coverage'],0)
        self.assertIsNone(info['accuracy'])
        self.assertIsNone(info['paired_gain'])

    def test_dates_have_equal_weight(self):
        rows=pd.DataFrame({'session':['a','a','a','b'],'actual':[1,1,1,1],
                           'pred':[1,1,1,0],'control':[0,0,0,1]})
        info=assess(rows,[True]*4)
        self.assertEqual(info['accuracy'],.5)
        self.assertEqual(info['paired_gain'],0)

    def test_real_legacy_selector_can_report_gain_for_identical_decisions(self):
        app=Path(__file__).resolve().parents[2]
        sys.path.insert(0,str(app))
        from src.intelligence.direction_metrics import selective_thresholds
        dates=pd.date_range('2025-01-01',periods=50)
        rows=pd.DataFrame([(day,actual,probability) for day in dates
                           for actual,probability in [(1,.80)]*20+[(0,.55)]*20],
                          columns=['session','actual','probability'])
        rows['origin_time']=rows.session
        rows['pred']=1
        rows['control']=1
        legacy=selective_thresholds(rows,rows.actual,rows.probability,levels=(.65,))['0.65']
        self.assertIsNotNone(legacy)
        self.assertEqual(legacy['majority_baseline_gain_lower'],.5)
        corrected=assess(rows,rows.probability.ge(legacy['probability_confidence']))
        self.assertEqual(corrected['paired_gain'],0)
