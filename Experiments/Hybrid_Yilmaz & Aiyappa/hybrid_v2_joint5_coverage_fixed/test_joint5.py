import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
import hybrid_controls as h


class TestJoint(unittest.TestCase):
    def test_weighted_ties(self):
        y = np.array([1,0,0,1,1,0])
        scores = np.array([2,3,1,1,3,3])
        for w in (np.ones(6), np.arange(1.,7.)):
            auc, mass = h.joint_auc(y, scores, w)
            self.assertAlmostEqual(auc, roc_auc_score(y,scores,sample_weight=w))
            self.assertEqual(mass, w[y==1].sum()*w[y==0].sum())

    def test_cancellation_and_coverage(self):
        edges = np.array([[0,1],[1,0],[2,3],[3,2],[4,5]])
        cells = h.joint_cells(edges, np.array([0,1,2,3,4,4]))
        self.assertEqual(len(cells),15)
        rows, summary = [], []
        h.joint_score(cells, np.array([1,0,1,0,1]), np.array([2,1,1,2,3]),
                      np.ones(5), rows, summary)
        self.assertEqual(len(rows),30)
        for r in summary:
            self.assertEqual(r['eligible_bins'],2)
            self.assertEqual(r['positive_coverage'],2/3)
            self.assertEqual(r['negative_coverage'],1)
            self.assertEqual(r['within_auc'],.5)
            self.assertEqual(r['mean_abs_gap'],.5)

    def test_no_overlap(self):
        rows, summary = [], []
        cells = h.joint_cells(np.array([[0,1],[2,3]]), np.array([0,1,2,3,4,4]))
        h.joint_score(cells,np.array([1,0]),np.array([1,0]),np.ones(2),rows,summary)
        self.assertIsNone(summary[0]['within_auc'])
        self.assertEqual(summary[0]['eligible_bins'],0)
