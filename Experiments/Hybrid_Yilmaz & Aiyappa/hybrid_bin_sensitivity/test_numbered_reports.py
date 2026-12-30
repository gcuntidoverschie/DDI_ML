import unittest
from numbered_reports import tables


class TestNumberedReports(unittest.TestCase):
    def test_full_names(self):
        raw = {"R138":["R138","B",.1,"degree","cres",20,5,.45,.55,.60,None],
               "R144":["R144","B",.1,"degree_plus_cn","cres",20,5,.75,.72,.8,None]}
        names = tables(raw)
        row = names["evaluation_overview"][1][0]
        self.assertEqual(row[1], "Yılmaz degree-balanced sampling")
        self.assertEqual(row[3:5], ["Degree-only logistic regression", "CRESCENDDI test"])
        for header, rows in names.values():
            self.assertEqual(header[2], "Training strength (λ)")
            self.assertEqual(header[-4:], ["Standard","Node-weighted","Within-bin","Node-weighted within-bin"])
        gain = names["cn_increment_comparison"][1][0]
        self.assertEqual(gain[3],"R138")
        self.assertAlmostEqual(gain[7],.30)
        self.assertIsNone(gain[-1])
        self.assertAlmostEqual(names["shortcut_comparison"][1][0][7],.05)


    def test_export_filenames(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from numbered_reports import generate

        stems = ("evaluation_overview", "validation", "heuristics", "sensitivity",
                 "shortcut_comparison", "cn_increment_comparison")
        with TemporaryDirectory() as tmp, patch("numbered_reports.collect",return_value={}):
            root = Path(tmp)
            generate(root,root)
            expected = {f"{stem}_full_names.{ext}" for stem in stems for ext in ("csv","md")}
            expected.add("evaluation_overview_full_names.xlsx")
            self.assertEqual({f.name for f in root.iterdir()}, {"full_names"})
            self.assertEqual({f.name for f in (root/"full_names").iterdir()},expected)
