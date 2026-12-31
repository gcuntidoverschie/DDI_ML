import unittest
import numpy as np
import pandas as pd
import sweep as s
import reports as r


class Checks(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(s.GRID)),27)
        self.assertIn((15,50,1),s.GRID)
        self.assertEqual(len(s.GRID)*len(s.STAGES)*len(s.LEVELS)*4*3,1296)

    def test_stages(self):
        rng = np.random.default_rng(42)
        x = np.sort(rng.normal(size=(1500,2)),axis=1)
        y = (x.sum(axis=1)+rng.normal(size=len(x))>0).astype(int)
        test = x[:200]
        with s.threadpool_limits(limits=1):
            for w in (None,rng.uniform(.9,1.1,len(y))):
                for params in [(15,50,1),(31,20,0),(7,200,10)]:
                    staged = s.predict_stages(x,y,w,params,1,test)
                    for rounds in s.STAGES:
                        separate = s.model(params,1,rounds).fit(x,y,sample_weight=w)
                        np.testing.assert_allclose(staged[rounds],separate.decision_function(test),
                                                   atol=1e-12,rtol=1e-12)

    def test_no_test_selection(self):
        rows = []
        for rounds,v,t in [(80,.15,.01),(150,.02,.45)]:
            for panel,gap in [(r.VAL,v),('Test',t)]:
                rows.append(dict(zip(r.GROUP+r.PARAMS+['Mean absolute gap'],
                    ['Hybrid',0,panel,'Standard',rounds,15,50,1,gap])))
        self.assertEqual(r.select(pd.DataFrame(rows)).Iterations.tolist(),[80,80])

    def test_coverage(self):
        y = np.array([0,1,0,1])
        cells = [(1,1,np.arange(4))]
        for limit,expected in [(1,.5),(20,None)]:
            row = s.evaluate(y,np.ones(4),np.ones(4),cells,limit)
            self.assertEqual(row['Within-bin'],expected)
