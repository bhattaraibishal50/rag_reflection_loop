"""Tests for the labelling page's contents. Free: made-up claims, no model calls.

Run:  python tests/test_labelling_page.py      (or: make validation-test)
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config.config import cfg  # noqa: E402
from eval import make_labelling_page as page  # noqa: E402


class LabellingPage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("results_dir", "images_dir"):
            old = getattr(cfg, name)
            object.__setattr__(cfg, name, self.dir)
            self.addCleanup(object.__setattr__, cfg, name, old)
        (self.dir / "leaf.jpg").write_bytes(b"jpeg-bytes")
        rows = [{"claim_id": f"leaf.jpg__{s}__{i}", "system": s, "image": "leaf.jpg",
                 "true_label": "Early Blight", "query": "What is it?",
                 "claim_text": f"claim {s}{i} </script>", "human_label": "",
                 "diagnosis": f"diagnosis {s}", "context": "[a.pdf] first\n\n[b.pdf] second"}
                for s in "AB" for i in range(2)]
        pd.DataFrame(rows).to_csv(self.dir / "human_labels_template.csv", index=False)
        pd.DataFrame({"claim_id": [r["claim_id"] for r in rows], "judge_label": 1}).to_csv(
            self.dir / "judge_labels.csv", index=False)

    def build(self):
        with contextlib.redirect_stdout(io.StringIO()):
            html = page.build_page().read_text()
        data = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
        return html, json.loads(data.group(1))

    def test_every_claim_is_included_once_with_its_evidence(self):
        _, data = self.build()
        claims = [c["id"] for o in data["outputs"] for c in o["claims"]]
        self.assertEqual(sorted(claims), sorted(f"leaf.jpg__{s}__{i}" for s in "AB" for i in range(2)))
        first = data["outputs"][0]
        self.assertEqual((first["true_label"], first["query"]), ("Early Blight", "What is it?"))
        self.assertEqual(first["passages"], ["[a.pdf] first", "[b.pdf] second"])
        self.assertEqual(data["images"]["leaf.jpg"], "data:image/jpeg;base64,anBlZy1ieXRlcw==")

    def test_judge_answers_are_not_in_the_page(self):
        html, _ = self.build()
        self.assertNotIn("judge_label", html)

    def test_system_is_not_given_as_a_field(self):
        _, data = self.build()
        self.assertFalse(any("system" in o for o in data["outputs"]))

    def test_page_loads_nothing_from_the_internet(self):
        html, _ = self.build()
        self.assertIsNone(re.search(r'(src|href)="https?:|fetch\(|XMLHttpRequest', html))

    def test_missing_sheet_is_explained(self):
        (self.dir / "human_labels_template.csv").unlink()
        with self.assertRaisesRegex(SystemExit, "make-validation-subset"):
            page.build_page()


if __name__ == "__main__":
    unittest.main()
