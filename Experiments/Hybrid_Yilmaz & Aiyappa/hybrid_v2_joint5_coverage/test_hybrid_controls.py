import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import hybrid_controls as h


class TestHybrid(unittest.TestCase):
    def setUp(self):
        self.data, _ = h.demo()
        self.train = self.data["train"]
        self.d = h.degree(self.train,100)
        self.blocked = h.validate(self.data,100,False)
        self.bins,_ = h.degree_bins(self.d,20)
        self.ids,self.groups,self.coverage = h.plan(self.train,self.blocked,self.d,self.bins,True,0)

    def test_shortage(self):
        self.assertLess(len(self.ids),len(self.train))
        self.assertEqual(len(self.ids),sum(x["retained"] for x in self.coverage))
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            h.plan(self.train,self.blocked,self.d,self.bins,False,0)

    def test_no_shortage(self):
        ids,g,_ = h.plan(self.train,self.blocked,self.d,np.zeros(100,dtype=int),False,0)
        np.testing.assert_array_equal(ids,np.arange(len(self.train)))
        for arm in "AB":
            neg = h.draw(arm,1,g,self.blocked,self.d,len(ids))[0]
            np.testing.assert_array_equal(neg,h.sample(self.blocked,self.d,arm=="B",1)[0])

    def test_draws(self):
        for arm in "ABCD":
            args = (arm,7,self.groups,self.blocked,self.d,len(self.ids))
            x = h.draw(*args)[0]
            np.testing.assert_array_equal(x,h.draw(*args)[0])
            self.assertFalse(self.blocked[tuple(x.T)].any())
            self.assertEqual(len(np.unique(h.keys(x,100))),len(self.ids))
            if arm in "CD":
                np.testing.assert_array_equal(np.sort(h.strata(x,self.bins)),
                    np.sort(h.strata(self.train[self.ids],self.bins)))

    def test_product_probabilities(self):
        d = np.array([1,1,9])
        groups = [(np.array([1,2]),1)]
        for weighted,target in [(True,.9),(False,.5)]:
            rate = np.mean([h.matched_draw(groups,d,weighted,s)[0,1]==2 for s in range(1500)])
            self.assertAlmostEqual(rate,target,delta=.05)

    def test_reversed_overlap(self):
        self.data["random"][0] = self.train[0,::-1]
        with self.assertRaises(ValueError):
            h.validate(self.data,100,False)

    def test_common_neighbours(self):
        graph = np.array([[0,1],[0,2],[1,3],[2,3]])
        cn = h.common_counts(graph,5)
        self.assertEqual(cn[0,3],2)
        self.assertEqual(cn[0,1],0)
        self.assertEqual(cn[4,3],0)
        x = h.features(np.array([[0,3],[3,0]]),h.degree(graph,5),cn)
        np.testing.assert_allclose(x,np.full((2,3),np.log(3)),rtol=1e-6)

    def test_identity(self):
        pairs = np.array([[1,2],[2,1],[0,2]])
        x = h.identity(pairs,4)
        self.assertEqual(x.nnz,6)
        np.testing.assert_array_equal(x @ np.array([3,5,7,10]),[12,12,10])

    def test_equal_degree_cycle(self):
        edges = np.array([[0,1],[1,2],[2,3],[3,0]])
        w, info = h.weights(edges,5,100)
        np.testing.assert_allclose(w,1)
        self.assertEqual(info["nodes"],4)
        self.assertEqual(info["effective_pairs"],4)

    def test_weight_update(self):
        edges = np.array([[0,1],[1,2],[2,3]])
        w, info = h.weights(edges,4,1)
        expected = np.array([np.sqrt(2),1,np.sqrt(2)])
        np.testing.assert_allclose(w,3*expected/expected.sum())
        self.assertLess(info["tv_after"],info["tv_before"])

    def test_weighted_fit_matches_repeating_rows(self):
        # A row with weight two should count as if I included it twice.
        x = np.arange(6, dtype=float)[:,None]
        y = np.array([1,0,1,0,1,0])
        w = np.array([2,0,1,1,0,2])
        indices = np.repeat(np.arange(6),w)
        result = h.fit_classifier(x,y,w.astype(float))
        reference = h.fit_classifier(x[indices],y[indices])
        np.testing.assert_allclose(result.coef_,reference.coef_,atol=1e-6)
        self.assertFalse(np.allclose(result.coef_,h.fit_classifier(x,y).coef_))
        with self.assertRaises(ValueError):
            h.fit_classifier(x,y,w*2)

    def test_unit_weight_diagnostics(self):
        pos,neg = self.train[:50],self.train[50:100]
        base = h.diagnose(pos,neg,self.d,self.bins)
        check = h.training_diagnostics(pos,neg,np.ones(50),np.ones(50),self.d,self.bins)
        for k,v in base.items():
            self.assertAlmostEqual(v,check[k])

    def test_weak_settings(self):
        self.assertEqual(h.STRENGTHS,(0,.01,.025,.05,.10,.15,.20,.25,.50,.75,1))
        self.assertEqual(set(h.ARMS),set("ABCD"))
        full = np.array([0.,.25,.75,3.])
        for strength in h.STRENGTHS:
            w = h.blend(full,strength)
            # The mean weight stays at one, so I can check ESS independently.
            expected = len(w)/(1 + strength**2 * full.var())
            self.assertAlmostEqual(h.weight_summary(w),expected)

    def test_moderation(self):
        full = np.array([0.,0.5,2.5])
        np.testing.assert_allclose(h.blend(full,0),1)
        np.testing.assert_allclose(h.blend(full,1),full)
        np.testing.assert_allclose(h.blend(full,.5),[.5,.75,1.75])
        for strength in h.STRENGTHS:
            self.assertAlmostEqual(h.blend(full,strength).mean(),1)
        with self.assertRaises(ValueError):
            h.blend(full,1.1)

    def test_concentration(self):
        ess = [h.weight_summary(h.blend(np.array([.1,.1,2.8]),s)) for s in h.STRENGTHS]
        self.assertEqual(ess[0],3)
        self.assertTrue(np.all(np.diff(ess)<0))

    def test_disk_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/"frozen_r5"
            source.mkdir()
            files = Path(__file__).with_name("frozen_r5_files.json")
            for key, name in json.loads(files.read_text()).items():
                np.save(source/name,self.data[key])
            out = root/"out"
            a = SimpleNamespace(demo=False,custom=True,nodes=100,data_dir=root,files=files,out=out,
                                n_bins=20,allow_partial=True,subset_seed=0,indices=None,
                                seeds=[0,1],save_negatives=True)
            h.run(a)
            def read(name):
                with (out/name).open() as f:
                    return list(csv.DictReader(f))
            self.assertEqual(json.loads((out/"manifest.json").read_text())["status"],"complete")
            # Check every batch, including later seeds of the same arm.
            from collections import Counter
            fields = ("model","arm","seed","strength","panel","evaluation")
            def run_key(row):
                return tuple(row[k] for k in fields)
            bins = read("joint5_bins.csv")
            runs = read("joint5_runs.csv")
            self.assertEqual(Counter(map(run_key,bins)), Counter({run_key(r):15 for r in runs}))
            expected = {(r["panel"],r["evaluation"]):int(r["eligible_bins"])
                        for r in read("joint5_coverage.csv") if r["min_per_class"]=="20"}
            for r in read("joint5_sensitivity.csv"):
                if r["min_per_class"]=="20":
                    count = expected[r["panel"],r["evaluation"]]
                    self.assertEqual(int(r["eligible_bins"]),count)
                    self.assertEqual(bool(r["within_auc"]),count>0)
            curves = read("lambda_comparison.csv")
            self.assertEqual(len(curves),792)
            self.assertEqual(len(read("lambda_validation.csv")),264)
            self.assertEqual(len(read("lambda_fits.csv")),264)
            self.assertEqual(len(read("lambda_degree_groups.csv")),2376)
            self.assertEqual(len(read("lambda_balance.csv")),88)
            measurements = read("lambda_metrics.csv")
            self.assertEqual(len(measurements),1584)
            overview = read("lambda_overview.csv")
            self.assertEqual(len(overview),132)
            self.assertTrue((out/"lambda_0.025"/"metrics.csv").exists())
            self.assertIn("| 0.025 |",(out/"lambda_overview.md").read_text())
            for row in overview:
                r = next(x for x in curves if x["model"]=="degree" and x["evaluation"]=="standard"
                         and all(x[k]==row[k] for k in ("arm","panel","strength")))
                self.assertAlmostEqual(float(row["degree_gap"]),float(r["gap"]))
            for r in curves:
                same = [x for x in measurements if all(x[k]==r[k] for k in
                        ("arm","panel","model","evaluation"))]
                def mean(s,k):
                    return np.mean([float(x[k]) for x in same if x["strength"]==s])
                self.assertAlmostEqual(float(r["delta_auroc_vs_0_25"]),
                    mean(r["strength"],"auroc")-mean("0.25","auroc"))
                self.assertAlmostEqual(float(r["delta_auroc_vs_0"]),
                    mean(r["strength"],"auroc")-mean("0.0","auroc"))
                self.assertAlmostEqual(float(r["gap_reduction_vs_1"]),
                    mean("1.0","gap")-mean(r["strength"],"gap"))
            full = read("all_configurations.csv")
            self.assertEqual(len(full),288)
            self.assertEqual(len(read("weighted_training/fits.csv")),24)
            self.assertEqual(len(read("training_balance.csv")),8)
            self.assertEqual(len(read("training_weights.csv")),16)
            self.assertEqual(len(read("degree_groups.csv")),432)
            self.assertEqual({x["configuration"] for x in full},
                             {a+str(i) for a in "ABCD" for i in range(1,5)})
            contrasts = read("training_comparison.csv")
            self.assertEqual(len(contrasts),72)
            for r in contrasts:
                def avg(config,key):
                    return np.mean([float(x[key]) for x in full if x["configuration"]==config
                                    and x["panel"]==r["panel"] and x["model"]==r["model"]])
                self.assertAlmostEqual(float(r["delta_auroc"]),
                    avg(r["second"],"auroc")-avg(r["first"],"auroc"))
                self.assertAlmostEqual(float(r["gap_reduction"]),
                    avg(r["first"],"gap")-avg(r["second"],"gap"))
            rows = read("metrics.csv")
            self.assertEqual(len(rows),78)
            weighted = read("weighted/metrics.csv")
            self.assertEqual(len(weighted),78)
            self.assertEqual(len(read("weights.csv")),6)
            self.assertEqual(len(read("weighted/comparison.csv")),54)
            changes = read("evaluation_comparison.csv")
            self.assertEqual(len(changes),42)
            for x,y in zip(rows,weighted):
                self.assertAlmostEqual(float(x["prevalence"]),float(y["prevalence"]))
                self.assertEqual(x["positive_sha256"],y["positive_sha256"])
            for item in changes:
                diffs = [float(y["auroc"])-float(x["auroc"]) for x,y in zip(rows,weighted)
                         if all(x[k]==item[k] for k in ("model","arm","panel"))]
                self.assertAlmostEqual(float(item["delta_auroc"]),np.mean(diffs))
            for panel in h.PANELS:
                with np.load(out/(panel+"_evaluation.npz")) as data:
                    y,w = data["labels"],data["weights"]
                    for k in (0,1):
                        self.assertAlmostEqual(w[y==k].sum(),(y==k).sum())
                    scores = np.log1p(self.d[data["pairs"]]).sum(axis=1)
                    r = next(x for x in weighted if x["panel"]==panel and x["model"]=="degree_product_log1p")
                    self.assertAlmostEqual(float(r["auroc"]),h.roc_auc_score(y,scores,sample_weight=w))
                    self.assertAlmostEqual(float(r["ap"]),h.average_precision_score(y,scores,sample_weight=w))
            self.assertEqual(len(read("summary.csv")),36)
            self.assertEqual(len(read("comparison.csv")),54)
            self.assertEqual(len({r["positive_sha256"] for r in read("sampling.csv")}),1)
            for r in rows:
                self.assertEqual(r["positive_sha256"],h.digest(self.data["test"]))
                self.assertEqual(r["negative_sha256"],h.digest(self.data[r["panel"]]))
            for r in read("comparison.csv"):
                def gap(arm):
                    return np.mean([abs(float(x["auroc"])-.5) for x in rows
                                    if x["model"]==r["model"] and x["arm"]==arm and x["panel"]==r["panel"]])
                self.assertAlmostEqual(float(r["gap_reduction"]),gap(r["first"])-gap(r["second"]))
            self.assertEqual(len(read("fits.csv")),24)
            self.assertEqual(read("heuristics.csv"),[x for x in rows if x["arm"]=="fixed"])
            self.assertEqual(len(read("heuristics.csv")),6)
            self.assertEqual(len(read("cn_increment.csv")),12)
            for r in read("cn_increment.csv"):
                def auc(model):
                    return np.mean([float(x["auroc"]) for x in rows if x["model"]==model
                                    and x["arm"]==r["arm"] and x["panel"]==r["panel"]])
                self.assertAlmostEqual(float(r["delta_auroc"]),auc("degree_plus_cn")-auc("degree"))
            report = out/"baseline_comparison.md"
            original = report.read_bytes()
            h.report_only(out)
            self.assertEqual(original,report.read_bytes())
            self.assertEqual(len(read("baseline_deltas.csv")),72)
            self.assertNotIn("Table 4",report.read_text())
            meta = json.loads((out/"manifest.json").read_text())
            # Exercise historical formatting with a temporary fixture only.
            meta["options"]["custom"] = False
            h.baseline_report(out,meta,rows)
            self.assertIn("0.8799 | 0.3280 | 0.3289",report.read_text())
            self.assertEqual(len(read("baseline_comparison.csv")),21)
            self.assertEqual(len(read("baseline_deltas.csv")),108)
            for r in read("baseline_deltas.csv"):
                self.assertAlmostEqual(float(r["delta_auroc"]),float(r["mean_auroc"])-float(r["reference_auroc"]))
            with self.assertRaises(ValueError):
                h.baseline_report(out,meta,rows[:-1])
            with self.assertRaises(FileExistsError):
                h.run(a)

if __name__=="__main__":
    unittest.main()
