# Progress

**Updated:** 2026-12-30 · **Stage:** benchmark done, judge validation open

The full benchmark ran on 2026-09-20 and found no measurable accuracy gain from reflection,
at higher latency ([thesis, Chapter 4](docs/report/thesis.md)). Hallucination results are
provisional until the judge gate passes.

## Checklist

### Done

- [x] Both systems, retrieval and demo built
- [x] 100-case benchmark set curated
- [x] Full benchmark run: 600 diagnoses (as reported in the thesis)
- [x] Thesis written, wording corrected, references checked
- [x] Proposal and thesis available as Markdown and PDF
- [x] Agent instructions, docs and `make verify` set up
- [x] Documentation pull request merged into `main`

### 1. Must do before submitting

- [ ] **Copy `benchmark_raw.csv`** from the other computer, where the author has the 2026-09-20
  results. Available after 2027-01-03. Copy all of `eval/results/` and `chroma_db/`, since
  both are gitignored, and keep a backup. Do not pay for a rerun
- [ ] **Validate the judge** ([plan](docs/plans/judge-validation.md))
  - [x] Images (100) and PDFs (11) in place; the PDFs give 152 chunks, as in thesis §4.2
  - [x] Add the API key to `.env` and install the requirements
  - [x] Give annotators the retrieved context and true label
  - [x] Build the index: `python cli.py ingest` (paid)
  - [x] Generate the claims to label (paid): 133 claims from 13 cases
  - [ ] One or two people label them with `eval/results/labelling_page.html`
  - [ ] Run `validate-judge`; κ ≥ 0.60
  - [ ] Fill in the `[TBD]` values in thesis §4.3
- [ ] Settle the bootstrap sample count in §4.4: thesis says 5,000, code uses 10,000
- [ ] Recalculate intervals per case, and count unreadable judge replies (needs `benchmark_raw.csv`)
- [ ] Add the supervisor's name to the Acknowledgment
- [ ] Add a reference for the FAO "20–40%" yield-loss figure in §1.2
- [ ] Compare the thesis with the university's format rules (cover, page numbers, contents, length)
- [ ] Reread §4.7 and §5.3, which were reworded, and confirm the argument is yours
- [ ] Update the abstract and the "provisional" notes once the judge result is known
- [ ] Run `make report`, read the PDF once in full, and submit

### 2. Should do

- [ ] Review and merge the Opus support branch, `feat/opus-support`
- [ ] Add result charts to Chapter 4 with `make plots` (needs `benchmark_raw.csv`)
- [ ] Add the `gemini-3.6-flash` price to `eval/pilot.py`; the projected cost is unknown without it
- [ ] Prepare the defense: slides and a tested demo

### 3. Optional: second model ([plan](docs/plans/second-model.md))

- [x] Opus 5.6 runs both systems through the Claude subscription; diagnosis text is saved
- [ ] Pilot 8 cases to measure plan use (needs the Gemini key and index)
- [ ] Decide: subscription, API key or future work
- [ ] Run 100 cases and report them as a separate experiment

### 4. Other optional improvements

New experiments, such as an independent judge or better retrieval, are in the
[roadmap](docs/plans/roadmap.md). The thesis can be submitted without them.

## Log

Newest first, one line per change of state.

- **2026-12-30** Built the index (152 chunks) and generated 133 claims from 13 cases for judge validation; about $0.40. Added an offline labelling page. Human labels are next.
- **2026-12-30** The author confirmed the raw results are on another computer, available after 2027-01-03.
- **2026-12-30** Merged the documentation pull request into `main`.
- **2026-12-30** Added Claude Opus 5.6 support, saved diagnosis text, and save-as-you-go benchmark runs. No benchmark run.
- **2026-12-30** Restored the 100 test images and 11 PDFs for judge validation.
- **2026-12-30** Replaced the milestones with a full checklist; searched this Mac for `benchmark_raw.csv` without success.
- **2026-12-30** Checked the thesis references and corrected the list.
- **2026-12-30** Corrected thesis wording and recorded all changes from the proposal; no results changed.
- **2026-12-30** Added the original proposal (PDF and Markdown) and a PDF build of the thesis.
- **2026-12-30** Added agent instructions, docs structure and `make verify`; fixed the smoke
  test, which had stopped matching the code; moved `REPORT.md` to `docs/report/thesis.md`.
- **2026-09-20** Ran the full benchmark on `gemini-3.6-flash`; wrote Chapters 4 and 5.
- **2026-09-20** Curated the 100 cases, replaced 3 dead PDF sources, fixed RAGAS scoring.
- **2026-07-20** Restructured the project and added datasets.
- **2026-06-15** Created the project, with Gemini embeddings, RAGAS and Docker.
