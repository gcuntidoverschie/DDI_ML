import unittest
from argparse import Namespace
import numpy as np
import hybrid_controls as h
from bin_sweep import BINS, LEVELS, prepare


class TestSweep(unittest.TestCase):
    def test_fixed_feasibility(self):
        a = Namespace(demo=True, custom=False, design="both", subset_seed=0)
        shared, rows, _ = prepare(a)
        data,_ = h.demo()
        train = data["train"]
        d = h.degree(train,100)
        blocked = h.validate(data,100,False)
        self.assertEqual([row["training_bins"] for row in rows],[1,5,10,15,20,30,40])
        self.assertEqual(LEVELS,(0,.01,.05,.1,.25,.5,1))
        for count in BINS:
            bins,_ = h.degree_bins(d,count)
            ids,groups,_ = h.plan(train[shared],blocked,d,bins,False,0)
            self.assertEqual(len(ids),len(shared))
            for strategy in ("C","D"):
                neg,_,_ = h.draw(strategy,0,groups,blocked,d,len(ids))
                np.testing.assert_array_equal(np.sort(h.strata(neg,bins)),
                                              np.sort(h.strata(train[shared],bins)))
