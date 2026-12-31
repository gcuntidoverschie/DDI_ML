import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np
import nonlinear as n


class Checks(unittest.TestCase):
    def test_ties_and_coverage(self):
        y = np.array([1,0,1,0])
        cells = [(0,0,np.array([0,1])),(1,1,np.array([2,3]))]
        row = n.evaluate(y,np.ones(4),np.ones(4),cells,1)
        for key in n.SCORES:
            self.assertEqual(row[key],.5)
        self.assertIsNone(n.evaluate(y,np.ones(4),np.ones(4),cells,2)["Within-bin"])

    def test_cancellation(self):
        y = np.array([1,0,1,0])
        cells = [(0,0,np.array([0,1])),(1,1,np.array([2,3]))]
        row = n.evaluate(y,np.array([1,0,0,1]),np.ones(4),cells,1)
        self.assertEqual(row["Within-bin"],.5)
        self.assertEqual(row["Mean absolute within-cell gap"],.5)

    def test_pilot_and_resume(self):
        with tempfile.TemporaryDirectory() as folder, n.threadpool_limits(limits=1):
            a = Namespace(out=Path(folder),pilot=True,demo=True,previous=None)
            n.run(a)
            table = n.read(a.out/"pilot"/"evaluation_overview.csv")
            self.assertEqual(len(table),384)
            for level in (0., .01, .10):
                for model in n.MODELS:
                    subset = [r for r in table if float(r["Training strength (λ)"]) == level
                              and r["Classifier"] == model]
                    self.assertEqual(len(subset),64)
            self.assertEqual(len(list((a.out/"checkpoints").glob("*.json"))),8)
            with patch.object(n,"fit",side_effect=AssertionError("Repeated fit")):
                n.run(a)
            self.assertEqual(n.read(a.out/"pilot"/"evaluation_overview.csv"),table)
