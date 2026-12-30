# Roadmap

Priority order. Tick items in [PROGRESS.md](../../PROGRESS.md), not here.

## 1. Needed for the thesis

1. **Recover `benchmark_raw.csv`** from the machine that ran the 2026-09-20 benchmark and
   back it up. Without it, the reported numbers cannot be rechecked.
2. **Pass the judge gate:** follow [judge-validation.md](judge-validation.md).
3. **Settle the [open issues](../report/open-issues.md)** in the report.

## 2. Stronger evidence

4. **Independent judge.** Rescore with a non-Gemini model. This needs a provider switch in
   `src/llm/client.py` and `eval/metrics.py`, and saved diagnosis text (see item 5).
5. **Save each diagnosis and its context.** The benchmark CSV stores scores only, so any
   rescoring currently means paying to regenerate every diagnosis.
6. **Harder cross-domain cases.** Both systems scored 100%, so RQ3 has no headroom.

## 3. Improving the system

7. **Symptom-aware retrieval.** Describe the photo first, then search with that description.
8. **Critic with new information,** such as a separate image classifier's prediction.
9. **Field photos** in place of PlantVillage's uniform backgrounds.

Items 7–9 change the experiment. Apply shared changes to both systems and report them as a
new run, separate from the 2026-09-20 results.
