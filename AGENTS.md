# Crop Reflection RAG

Master's thesis experiment: does an Actor–Critic reflection loop (System B) hallucinate less
than single-pass RAG (System A) on crop-disease photos? It is a controlled comparison, so
protecting the experiment matters more than improving either system.

## Read when

- Starting any task: [PROGRESS.md](PROGRESS.md) for current state and next steps.
- Changing `src/` or `eval/`: [docs/flow.md](docs/flow.md) for control flow and edge cases.
- Running any paid command: [run-experiment](.agents/skills/run-experiment/SKILL.md).
- Running on a Claude model: [docs/plans/second-model.md](docs/plans/second-model.md).
- Editing the thesis: [docs/report/open-issues.md](docs/report/open-issues.md). Edit `thesis.md`,
  then run `make report` to rebuild `thesis.pdf`.
- Comparing with the original plan: [docs/proposal/changes.md](docs/proposal/changes.md). The
  proposal itself is a historical record; leave it as submitted.
- Choosing what to build: [docs/plans/roadmap.md](docs/plans/roadmap.md).

## Commands

`python cli.py --help` lists every pipeline step. Before finishing any change, run
`make verify`: it is free, needs no API key, and must pass.

These call the paid Gemini API, so get the user's approval for each run: `ingest`,
`retrieve`, `diagnose`, `pilot`, `make-validation-subset`, `benchmark`, and diagnoses in `demo`. With `--model claude-*` they also use the
user's Claude plan limits.

## Protecting the experiment

- **Change both systems or neither.** Actor model, Actor prompt, retriever and knowledge base
  are shared. The Critic loop is the only allowed difference.
- **`prompts/` and `config/config.py` are experiment inputs.** Prompt files, including the
  judge rubric, are sent verbatim, so even a wording fix changes the experiment. Edit them
  only when the task is to change the experiment.
- **`data/ground_truth.csv` is generated.** Change `src/rag/curate_ground_truth.py` and rerun it.
- **`benchmark` resumes from its results file.** Models get separate files, and changed model
  settings are refused. Changed prompts, data or retrieval are not detected: move the file
  aside first, or old and new results get mixed.
- **Results are gitignored and costly to replace.** Back up `eval/results/` before any rerun.

## Reporting results

- Every number in the thesis comes from a measured run. Unmeasured values stay `[TBD]`.
- Hallucination rates are provisional until judge validation reaches κ ≥ 0.60.
- [docs/report/thesis.md](docs/report/thesis.md) is the only home for measured results; link to it.

## Code gotchas

- Get the retriever through `get_retriever()`. Building Chroma clients concurrently crashes.
- Keep the persistent RAGAS event loop in `eval/metrics.py`; its docstring explains why.
- Keep the LangChain and RAGAS version bounds in `requirements.txt`; newer majors conflict.
- The cross-domain query is the `notes` column, verbatim. The query builder is duplicated in
  `run_benchmark.py`, `pilot.py` and `make_validation_subset.py`; change all three together.

## Finishing

Update [PROGRESS.md](PROGRESS.md) when a task changes project state: tick or add checklist
items, and add one log line. Edit this file for agent rules: `CLAUDE.md` and `GEMINI.md` import it.
