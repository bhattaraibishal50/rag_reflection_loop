"""Tests for the judge-validation labelling sheet. Free: fake systems and a fake judge.

Run:  python tests/test_validation_subset.py      (or: make validation-test)
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config.config import cfg  # noqa: E402
from eval import make_validation_subset as mvs  # noqa: E402


class LabellingSheet(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = Path(tmp.name) / "results"
        gt = Path(tmp.name) / "gt.csv"
        gt.write_text("image_filename,true_label,crop,case_type,notes\n"
                      "a.jpg,Early Blight,tomato,ambiguous,\nb.jpg,REJECT,corn,cross_domain,Is my potato ill?\n")
        for name, value in {"results_dir": self.results, "ground_truth_csv": gt}.items():
            old = getattr(cfg, name)
            object.__setattr__(cfg, name, value)
            self.addCleanup(object.__setattr__, cfg, name, old)

        self.calls, self.fail_at, self.unreadable = 0, None, False

        def diagnose(image, query):
            self.calls += 1
            if self.calls == self.fail_at:
                raise RuntimeError("connection lost")
            return {"diagnosis": f"diagnosis {self.calls}", "context": "[pdf] passage"}

        def judge(*args, **kwargs):
            if self.unreadable:
                return {"claims": [], "hallucination_rate": None}
            return {"claims": [{"text": "rings", "label": 1}, {"text": "spots", "label": 0}]}

        self.enterContext(mock.patch.object(mvs, "system_a", mock.Mock(diagnose=diagnose)))
        self.enterContext(mock.patch.object(mvs, "system_b", mock.Mock(diagnose=diagnose)))
        self.enterContext(mock.patch.object(mvs, "hallucination_rate", judge))
        self.out = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.out))

    def read(self, name):
        return pd.read_csv(self.results / name)

    def test_annotators_get_everything_the_judge_saw(self):
        mvs.make_subset(2)
        sheet = self.read("human_labels_template.csv").set_index("claim_id")
        row = sheet.loc["a.jpg__A__0"]
        self.assertEqual((row["true_label"], row["claim_text"], row["context"]),
                         ("Early Blight", "rings", "[pdf] passage"))
        self.assertTrue(row["diagnosis"].startswith("diagnosis"))
        self.assertTrue(sheet["human_label"].isna().all())

    def test_annotators_do_not_see_the_judge_labels(self):
        mvs.make_subset(2)
        self.assertNotIn("judge_label", self.read("human_labels_template.csv"))
        self.assertEqual(self.read("judge_labels.csv")["judge_label"].tolist(), [1, 0] * 4)

    def test_interrupted_run_keeps_finished_work_and_resumes(self):
        self.fail_at = 3
        with self.assertRaises(RuntimeError):
            mvs.make_subset(2)
        self.assertEqual(len(self.read("judge_labels.csv")), 4)
        self.fail_at = None
        mvs.make_subset(2)
        self.assertEqual(self.calls, 3 + 2)  # two outputs were kept, two were missing
        self.assertEqual(len(self.read("judge_labels.csv")), 8)

    def test_finished_run_is_not_paid_for_twice(self):
        mvs.make_subset(2)
        before = (self.results / "judge_labels.csv").read_text()
        mvs.make_subset(2)
        self.assertEqual(self.calls, 4)
        self.assertEqual((self.results / "judge_labels.csv").read_text(), before)

    def test_unreadable_judge_replies_are_reported(self):
        self.unreadable = True
        mvs.make_subset(2)
        self.assertIn("4 judge replies could not be read", self.out.getvalue())


if __name__ == "__main__":
    unittest.main()
