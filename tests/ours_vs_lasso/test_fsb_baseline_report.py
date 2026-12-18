"""Small software fixtures only. Never open FSB training data or outcomes."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'/'ours_vs_lasso'))
try:
    from report_fsb_baselines import score, summarize
finally:
    sys.path.pop(0)


class TestFSBReport(unittest.TestCase):
    def test_ties_are_not_guaranteed_hits(self):
        result=score([0,1],[0,1],np.array([.5,.5,.5,.5]))
        self.assertTrue(result['tie'])
        self.assertEqual((result['low'],result['recall'],result['high']),(0,1,1))

    def test_independent_of_selected_index_order(self):
        values=np.array([.25,.25,.25,.75])
        result=score([0,3],[1,3],values)
        self.assertEqual((result['low'],result['high']),(.5,1))
        self.assertEqual(score([3,0],[1,3],values),result)

    def test_all_remaining_boundary_columns_are_true(self):
        result=score([0,1],[1,2],np.array([.6,.1,.1]))
        self.assertTrue(result['tie'])
        self.assertEqual((result['low'],result['high']),(.5,.5))

    def test_set_only_result_has_no_scores(self):
        self.assertEqual(score([0,3],[1,2])['tie'],'')
        with self.assertRaises(AssertionError):
            score([3,3],[1,2])
        with self.assertRaises(AssertionError):
            score([1,2],[1,2],np.array([.4,.3,.1]))

    def test_omit_invalid_keep_zero_and_pair_with_same_fold(self):
        def row(method,name,value):
            return dict(name=name,method=method,d=128,task='xor',status='accepted',recall=value,
                        low=value,high=value,tie='',flagged_recall='')
        data=[row('Flow','a',.5),row('Flow','b',1),row('MM-U','a',0),
              dict(row('MM-U','b',''),status='nonfinite_validation',flagged_recall=1)]
        group=next(r for r in summarize(data) if (r['method'],r['task'],r['d'])==('MM-U','all','all'))
        self.assertEqual(group['full_mean'],'')
        self.assertEqual((group['accepted'],group['zero'],group['nonfinite']),(1,1,1))
        self.assertEqual((group['matched_mean'],group['flow_same_mean'],group['delta']),(0,.5,-.5))
        self.assertEqual(group['flagged_mean'],1)

    def test_partial_width_is_not_reported_as_five_widths(self):
        sample=dict(name='a',d=128,task='xor',status='accepted',recall=.5,
                    low=.5,high=.5,tie=False,flagged_recall='')
        out=list(summarize([dict(sample,method='Flow'),dict(sample,method='CGDFS')]))
        self.assertEqual({r['d'] for r in out if r['method']=='CGDFS'},{128})


if __name__=='__main__':
    unittest.main()
