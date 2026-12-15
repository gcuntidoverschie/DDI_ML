import unittest
import tempfile
from pathlib import Path
import subprocess
import sys
import numpy as np
import yilmaz_ddi as m


class TestExperiment(unittest.TestCase):
    def test_comparison(self):
        import csv
        summary = []
        for model in ["degree", "identity"]:
            for (training, evaluation), arm in m.ARMS.items():
                vals = [.8, .3, .4] if arm == "A" else [.6, .45, .5]
                for panel, value in zip(m.PANELS, vals):
                    summary.append(dict(model=model, training=training, evaluation=evaluation,
                                        panel=panel, mean_auc=value, sd_auc=.01, runs=5,
                                        mean_abs_auc_minus_half=abs(value-.5), mean_ap=.7))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            m.comparisons(out, summary, [], False)
            with (out/"comparison.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertAlmostEqual(float(rows[0]["auc_range"]), .5519)
            d = next(r for r in rows if r["arm"]=="D" and r["model"]=="degree")
            self.assertAlmostEqual(float(d["matched_gap_reduction_vs_Lise"]), .122)
            self.assertAlmostEqual(float(d["matched_delta_auc_vs_A"]), .15)
            self.assertAlmostEqual(float(d["range_reduction_vs_A"]), .35)
            self.assertEqual(rows[-1]["random_delta_auc_vs_Lise"], "")
            self.assertIn("0.9050 ± 0.0030", (out/"comparison.md").read_text())
            for synthetic in (True, False):
                m.comparisons(out, summary, [], synthetic, not synthetic)
                self.assertNotIn("Lise", (out/"comparison.md").read_text())

    def test_sampler(self):
        data, _ = m.demo()
        blocked = m.validate(data, 100, False)
        d = m.degree(data["train"], 100)
        for balanced in (False, True):
            e = m.sample(blocked, d, balanced, 0)[0]
            np.testing.assert_array_equal(e, m.sample(blocked, d, balanced, 0)[0])
            self.assertFalse(blocked[tuple(e.T)].any())
            self.assertEqual(len(np.unique(m.keys(e, 100))), 600)
            self.assertEqual(len(e), 600)

    def test_reversed_leak(self):
        data, _ = m.demo()
        data["test"][0] = data["train"][0, ::-1]
        with self.assertRaises(ValueError):
            m.validate(data, 100, False)

    def test_weights(self):
        e = np.array([[0,1], [1,2], [2,3], [3,0], [0,2]])
        w, audit = m.weights(e, 4, 100)
        self.assertAlmostEqual(w.sum(), len(e))
        self.assertLess(audit["tv_after"], audit["tv_before"])
        np.testing.assert_allclose(m.weights(e[:, ::-1], 4, 100)[0], w)
        star = np.array([[0,1], [0,2], [0,3]])
        self.assertGreater(m.weights(star, 4, 50)[1]["tv_after"], 0)

    def test_files_and_external_scores(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data, _ = m.demo()
            for key, x in data.items():
                np.save(root / m.ALIASES[key].split()[0], x)
            cmd = [sys.executable, m.__file__, "--custom", "--nodes", "100",
                   "--data-dir", td, "--seeds", "0"]
            subprocess.run(cmd + ["--out", root/"one"], check=True)
            z = {}
            for k in m.PANELS:
                with np.load(root/"one"/(k+"_evaluation.npz")) as f:
                    y, w = f["labels"], f["weights"]
                    self.assertAlmostEqual(w @ y / w.sum(), y.mean())
                    z[k+"_pairs"], z[k+"_labels"], z[k+"_scores"] = f["pairs"], y, y.astype(float)
            path = root/"external.npz"
            np.savez(path, **z)
            cmd += ["--evaluate-only", "--scores", path, "--out"]
            subprocess.run(cmd + [root/"two"], check=True)
            self.assertIn("external,external,random,ordinary,1,1.0", (root/"two"/"summary.csv").read_text())
            z["random_pairs"] = z["random_pairs"][::-1]
            np.savez(path, **z)
            proc = subprocess.run(cmd + [root/"three"], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("External pair order", proc.stderr)


if __name__ == "__main__":
    unittest.main()
