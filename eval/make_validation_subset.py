"""Generate the judge-validation subset (thesis §3.7).

This is the piece that FEEDS judge_validation.py. It runs a stratified subset of cases
through BOTH systems, has the LLM judge label each claim, and writes:

  eval/results/judge_labels.csv          (claim_id, judge_label)   ← the judge's calls
  eval/results/human_labels_template.csv (the claims, with the diagnosis, true label and
                                          retrieved context the judge saw; human_label blank)
  eval/results/validation_outputs.csv    (one row per diagnosis, saved as the run goes)

An interrupted run resumes from validation_outputs.csv, and a finished one is not repeated.
Move the three files aside to start on fresh cases or after changing a model or prompt.

Workflow (thesis §3.7):
  1. python cli.py make-validation-subset      # this script — needs API key + built index
  2. 1-2 annotators fill the `human_label` column (1 = hallucinated, 0 = supported) per
     prompts/judge_rubric.md, then save the file as data/human_labels.csv
  3. python cli.py validate-judge              # computes Cohen's kappa

Run:  python cli.py make-validation-subset [n_cases]
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from config.config import cfg
from eval.metrics import hallucination_rate
from src.systems import baseline as system_a
from src.systems.reflection import graph as system_b


def _stratified_cases(gt: pd.DataFrame, n_cases: int, seed: int = 0) -> pd.DataFrame:
    """Pick ~n_cases spanning difficulty levels (proportional per case_type)."""
    import random

    rng = random.Random(seed)  # fixed seed → reproducible subset
    picked: list = []
    for _, grp in gt.groupby("case_type"):
        idx = list(grp.index)
        rng.shuffle(idx)
        share = max(1, round(n_cases * len(grp) / len(gt)))
        picked.extend(idx[:share])
    return gt.loc[picked[:n_cases]]


def _query_for(row) -> str:
    if row["case_type"] == "cross_domain":
        return str(row["notes"])
    return f"What disease affects this {row['crop']}?"


def _write_labels(outputs: list[dict]) -> int:
    """Rebuild both label files from the saved outputs. Returns the number of claims."""
    judge_rows, human_rows = [], []
    for out in outputs:
        for i, claim in enumerate(json.loads(out["claims"])):
            cid = f"{out['image']}__{out['system']}__{i}"
            judge_rows.append({"claim_id": cid, "judge_label": claim.get("label")})
            human_rows.append({
                "claim_id": cid, "system": out["system"], "image": out["image"],
                "true_label": out["true_label"], "query": out["query"],
                "claim_text": claim.get("text", ""),
                "human_label": "",  # ← annotators fill this
                "diagnosis": out["diagnosis"], "context": out["context"],
            })
    pd.DataFrame(judge_rows).to_csv(cfg.results_dir / "judge_labels.csv", index=False)
    pd.DataFrame(human_rows).to_csv(cfg.results_dir / "human_labels_template.csv", index=False)
    return len(judge_rows)


def make_subset(n_cases: int = 13) -> None:
    gt = pd.read_csv(cfg.ground_truth_csv, comment="#")
    subset = _stratified_cases(gt, n_cases)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    saved = cfg.results_dir / "validation_outputs.csv"
    outputs = pd.read_csv(saved, keep_default_na=False).to_dict("records") if saved.exists() else []
    done = {(o["image"], o["system"]) for o in outputs}
    print(f"Selected {len(subset)} cases (of {len(gt)}); running both systems + judge "
          f"→ ~{len(subset) * 2} outputs, {len(done)} already saved...")

    for _, case in subset.iterrows():
        image = str(cfg.images_dir / case["image_filename"])
        query = _query_for(case)
        for sys_name, system in (("A", system_a), ("B", system_b)):
            if (case["image_filename"], sys_name) in done:
                continue
            res = system.diagnose(image, query)
            scored = hallucination_rate(res["diagnosis"], res["context"],
                                        case["true_label"], image_path=image)
            outputs.append({
                "image": case["image_filename"], "system": sys_name,
                "true_label": case["true_label"], "query": query,
                "diagnosis": res["diagnosis"], "context": res["context"],
                "judge_readable": scored.get("hallucination_rate") is not None
                                  or bool(scored.get("claims")),
                "claims": json.dumps(scored.get("claims", [])),
            })
            pd.DataFrame(outputs).to_csv(saved, index=False)
            _write_labels(outputs)
            print(f"  [{len(outputs)}/{len(subset) * 2}] {sys_name} {case['image_filename']}",
                  flush=True)

    unreadable = sum(str(o["judge_readable"]) != "True" for o in outputs)
    if unreadable:
        print(f"\n[!] {unreadable} judge replies could not be read, so they have no claims to label.")
    n_claims = _write_labels(outputs)
    print(f"\nWrote {n_claims} claim-level labels:")
    print(f"  {cfg.results_dir / 'judge_labels.csv'}   (judge labels)")
    print(f"  {cfg.results_dir / 'human_labels_template.csv'}   "
          "(blank human_label column — annotators fill this)")
    print("\nNEXT: annotators fill human_label (1=hallucinated, 0=supported) per "
          "prompts/judge_rubric.md,")
    print(f"      save as {cfg.root / 'data' / 'human_labels.csv'}, then: "
          "python cli.py validate-judge")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    make_subset(n)
