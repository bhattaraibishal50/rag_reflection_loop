# Open issues in the thesis

Found by comparing [thesis.md](thesis.md) with the code and the
[proposal](../proposal/proposal.md).

## Still open

| # | Where | Issue | Needs |
|---|---|---|---|
| 1 | §4.3 | The judge is not validated, so hallucination results are provisional | Human annotators ([plan](../plans/judge-validation.md)) |
| 2 | §4.4 | Intervals treat 3 repeats of 100 cases as 300 independent pairs. Disclosed in §5.4, not recalculated | `benchmark_raw.csv` |
| 3 | §4.4 | Reports 5,000 bootstrap samples; `run_benchmark.py` uses 10,000 | The author, or a recalculation |
| 4 | §4.4 | Judge replies that failed to parse are not counted. Their handling is disclosed in §3.6 | `benchmark_raw.csv` |
| 5 | Acknowledgment | Supervisor name is a placeholder | The author |
| 6 | §1.2 | The FAO 20–40% yield-loss figure has no reference | A source |

`benchmark_raw.csv` is not in the repository.

## Settled on 2026-12-30 (wording only)

- Abstract, §3.7, §3.8, §5.4: judge validation is described as pending, not done.
- §3.2: all changes from the proposal are listed.
- §3.6: how the hallucination rate is obtained, and that faithfulness ignores the image.
- §3.7, §4.3: Fleiss' κ removed, because only Cohen's κ is implemented.
- §4.7, §5.3, §5.5: low faithfulness is no longer attributed to retrieval alone.
- §5.3: the proposal's expectation is stated correctly.
- §5.4: "no effect of practical size" softened to what the interval supports.

## References checked on 2026-12-30

Checked against arXiv, Crossref and DataCite, except Kahneman (2011), a book. This covers
bibliographic details, not whether each source supports the claim it is cited for.

- *Agentic AI for smart and sustainable precision agriculture* is by Srinivasu et al. The
  thesis was right; the proposal's "Zhang et al." is wrong.
- Added AgMMU (Gauba et al., 2025), which was cited but missing from the list.
- Added the Hugging Face dataset the images came from.
- Corrected the Tomato Leaf Disease Dataset from 2025 to 2024 and added its authors.
