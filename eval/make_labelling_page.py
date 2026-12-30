"""Build one offline HTML page for labelling the judge-validation claims by hand.

Reads eval/results/human_labels_template.csv and writes eval/results/labelling_page.html,
with the photos inside it. The page keeps progress in the browser and saves the CSV that
`python cli.py validate-judge` reads. It holds no judge answers, and it does not show which
system wrote a diagnosis: the two for each photo appear in a shuffled order.

Run:  python cli.py labelling-page
"""
from __future__ import annotations

import base64
import json
import mimetypes
import random
from pathlib import Path

import pandas as pd

from config.config import cfg

_TEMPLATE = Path(__file__).with_name("labelling_page.html")


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _page_data(sheet: pd.DataFrame) -> dict:
    rng = random.Random(0)  # fixed seed: rebuilding the page keeps the same order
    outputs = []
    for image, of_image in sheet.groupby("image", sort=False):
        pair = []
        for _, rows in of_image.groupby("system", sort=False):
            first = rows.iloc[0]
            pair.append({
                "image": image, "true_label": first["true_label"], "query": first["query"],
                "diagnosis": first["diagnosis"],
                "passages": [p for p in first["context"].split("\n\n") if p.strip()],
                "claims": [{"id": i, "text": t}
                           for i, t in zip(rows["claim_id"], rows["claim_text"])],
            })
        rng.shuffle(pair)
        outputs.extend(pair)
    return {"outputs": outputs,
            "images": {name: _data_url(cfg.images_dir / name) for name in sheet["image"].unique()},
            "rubric": (cfg.prompts_dir / "judge_rubric.md").read_text()}


def build_page() -> Path:
    source = cfg.results_dir / "human_labels_template.csv"
    if not source.exists():
        raise SystemExit(f"{source} not found. Run `python cli.py make-validation-subset` first (paid).")
    data = _page_data(pd.read_csv(source, keep_default_na=False))
    # "<" is escaped so text such as "</script>" cannot end the data block early.
    payload = json.dumps(data).replace("<", "\\u003c")
    out = cfg.results_dir / "labelling_page.html"
    out.write_text(_TEMPLATE.read_text().replace("__DATA__", payload))
    print(f"Wrote {out}\nOpen it in a browser, label every claim, then save the CSV as "
          f"{cfg.root / 'data' / 'human_labels.csv'}")
    return out


if __name__ == "__main__":
    build_page()
