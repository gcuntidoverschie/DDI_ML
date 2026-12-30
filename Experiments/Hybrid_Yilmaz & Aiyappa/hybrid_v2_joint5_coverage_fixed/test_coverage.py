import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import hybrid_controls as h


class TestCoverage(unittest.TestCase):
    def test_mean_distance(self):
        x,y = np.array([4,1,9]),np.array([3,9,7])
        a,b = np.array([1.,2.,4.]),np.array([2.,4.,1.])
        self.assertAlmostEqual(h.mean_distance(x,y,a,b),
                               np.average(abs(x[:,None]-y),weights=np.outer(a,b)))

    def test_partial_support(self):
        e = np.array([[0,1],[0,2],[2,3],[4,5]])
        y = np.array([1,1,0,0])
        cells = h.joint_cells(e,np.array([0,1,1,0,4,4]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            h.coverage_report(out,{"p":(e,y,np.array([1.,1.,3.,1.]))},
                              {"p":cells},np.arange(6))
            with (out/"joint5_coverage.csv").open() as f:
                base, strict, weighted, _ = list(csv.DictReader(f))
            self.assertEqual(int(base["comparisons"]),2)
            self.assertEqual(float(base["negative_coverage"]),.5)
            self.assertEqual(float(weighted["negative_weight_coverage"]),.75)
            self.assertEqual(int(base["all_drugs_retained"]),4)
            self.assertEqual(int(strict["eligible_bins"]),0)
            self.assertEqual(strict["low_abs_diff"],"")

    def test_threshold_and_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            bins,runs = [],[]
            for seed, auc in enumerate([.6,.8]):
                key = dict(panel="cres",evaluation="standard",model="degree",arm="B",
                           strength=.1,seed=seed)
                for n in [19,20]:
                    bins.append(dict(**key,positives=20,negatives=n,comparison_mass=n*20,
                                     auroc=auc if n==20 else 0.))
                runs.append(dict(**key,eligible_bins=2,within_auc=auc*20/39,
                                 mean_abs_gap=.3,macro_auc=auc/2,macro_abs_gap=.3))
            h.write(out/"joint5_bins.csv",bins)
            h.sensitivity(out,runs)
            with (out/"joint5_sensitivity.csv").open() as f:
                base, strict = list(csv.DictReader(f))
            self.assertEqual(int(strict["eligible_bins"]),1)
            self.assertAlmostEqual(float(strict["within_auc"]),.7)
            self.assertLess(float(strict["within_auc_seed_ci_low"]),.7)
            self.assertGreater(float(strict["within_auc_seed_ci_high"]),.7)
