# Plan: validate the LLM judge

**Goal:** show the judge agrees with humans (Cohen's κ ≥ 0.60), so the hallucination rates
in the thesis can stop being provisional.

**Needs:** API key, images, built index, and one or two human annotators.

1. `python cli.py check` reports READY.
2. `python cli.py make-validation-subset 13` (paid) runs about 13 cases through both systems
   and writes `validation_outputs.csv`, `judge_labels.csv` and `human_labels_template.csv` to
   `eval/results/`. If it is interrupted, run it again to continue.
3. Back up all three files.
4. `python cli.py labelling-page` (free) builds `eval/results/labelling_page.html`, which works
   offline and saves `human_labels.csv`. Each annotator works alone, without seeing `judge_labels.csv` or
   `validation_outputs.csv`. For every claim, look at the
   image and set `human_label` to 1 (hallucinated) or 0 (supported) using the
   [rubric](../../prompts/judge_rubric.md).
   The sheet includes the true label, diagnosis and retrieved context that the judge saw.
5. Save the agreed labels as `data/human_labels.csv`, one row per `claim_id`.
6. `python cli.py validate-judge` prints κ, precision and recall.
7. Copy the values into [thesis §4.3](../report/thesis.md) and update
   [PROGRESS.md](../../PROGRESS.md).

**If κ < 0.60:** revise the rubric or judge model, then move the three files
aside and repeat from step 2 on fresh cases. The
benchmark must then be rescored with the new judge.

**Limits of the script:** it takes one human label per claim. Agreement between annotators,
and Fleiss' κ for three or more raters, must be calculated separately.
