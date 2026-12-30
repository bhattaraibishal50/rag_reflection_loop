---
name: run-experiment
description: Run the paid evaluation pipeline safely. Use before running ingest, pilot, make-validation-subset or benchmark, or when reproducing thesis results.
---

# Run an experiment

Each step is a gate: continue only when its condition holds.

1. **Back up.** Copy any existing files in `eval/results/` to a dated folder outside the
   repository. Done when every file there has a copy.
2. **Decide: resume or fresh.** Same models, prompts, data and settings as the existing
   `benchmark_raw.csv`: leave it and the run resumes. Anything changed: move it aside.
3. **Free checks.** `make verify` passes.
4. **Inputs.** `python cli.py check` prints READY. It names what is missing:
   `fetch-images`, `fetch-kb` (both free downloads) or `ingest` (paid).
   `fetch-images` rewrites `ground_truth_pool.csv`; confirm `git diff data/` is empty after.
5. **Retrieval.** `python cli.py retrieve "early blight vs septoria tomato"` returns passages
   about those diseases.
6. **Judge.** κ ≥ 0.60, following `docs/plans/judge-validation.md`. If the user chooses to
   proceed without it, label the results provisional.
7. **Cost.** `python cli.py pilot`. If the projected cost is $0, the model has no entry in
   `_PRICES` in `eval/pilot.py`: add its current published rate and recalculate. RAGAS
   tokens are never counted, so treat the figure as a lower bound. Show the user the
   projection and get approval for the full run.
8. **Run.** `python cli.py benchmark --workers 4`. Done when 600 rows exist and no
   `UNIT FAILED` lines remain; rerun the same command to fill gaps.
9. **Record.** Back up the new results, run `python cli.py plots`, then update
   `docs/report/thesis.md` and `PROGRESS.md` with the date, models and any failures.

Report no p-value where both systems tie on every pair: McNemar's test is undefined there,
even though the script prints `p=0.0000`.
