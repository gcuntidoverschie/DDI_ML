import unittest
import numpy as np
import pandas as pd
import sweep as s
import reports as r


class Checks(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(s.GRID)),72)
        self.assertIn((15,50,1,.08),s.GRID)
        self.assertEqual(len(s.GRID)*len(s.STAGES)*len(s.LEVELS)*len(s.STRATEGIES)*len(s.SEEDS)*len(s.BINS)*len(s.FEATURES),34560)

    def test_stages(self):
        rng = np.random.default_rng(42)
        x = np.sort(rng.normal(size=(1500,2)),axis=1)
        y = (x.sum(axis=1)+rng.normal(size=len(x))>0).astype(int)
        test = x[:200]
        with s.threadpool_limits(limits=1):
            for w in (None,rng.uniform(.9,1.1,len(y))):
                for params in [(15,50,1,.08),(63,20,0,.04),(7,200,10,.08)]:
                    staged = s.predict_stages(x,y,w,params,1,test)
                    for rounds in s.STAGES:
                        separate = s.model(params,1,rounds).fit(x,y,sample_weight=w)
                        np.testing.assert_allclose(staged[rounds],separate.decision_function(test),
                                                   atol=1e-12,rtol=1e-12)

    def test_no_test_selection(self):
        rows = []
        for feature in (r.D,r.C):
            for rounds,v,t in [(80,.25,.91),(150,.68,.12)]:
                for panel,auc in [(r.VAL,v),('Test',t)]:
                    rows.append(dict(zip(r.GROUP+r.PARAMS+['Mean absolute gap','Mean AUROC'],
                        [30,'Hybrid',0,feature,panel,'Standard',rounds,15,50,1,.08,abs(auc-.5),auc])))
        selected = r.select(pd.DataFrame(rows))
        for f,expected in [(r.D,80),(r.C,150)]:
            self.assertEqual(selected.loc[selected.Features==f,'Iterations'].tolist(),[expected]*2)

    def test_pairs(self):
        rows = []
        for level in s.LEVELS:
            for seed in range(2):
                for feature,auc in [(r.D,.3+level),(r.C,.8)]:
                    rows.append(dict(zip(r.GROUP+r.PARAMS+['Seed','AUROC','Gap'],
                        [20,'Hybrid',level,feature,'Test','Standard',80,15,50,1,.08,seed,auc,abs(auc-.5)])))
        gain,weight = r.pairs(pd.DataFrame(rows))
        np.testing.assert_allclose(gain['Direction-adjusted gain'],[.1,.11,.2])
        np.testing.assert_allclose(weight[weight.Features==r.D]['Mean gap change'],[-.01,-.1,-.09])

    def test_coverage(self):
        y = np.array([0,1,0,1])
        cells = [(1,1,np.arange(4))]
        for limit,expected in [(1,.5),(20,None)]:
            row = s.evaluate(y,np.ones(4),np.ones(4),cells,limit)
            self.assertEqual(row['Within-bin'],expected)
