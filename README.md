# Crop Reflection RAG

**Evaluating Multi-Agent Reflection Loops for Reducing Hallucinations in Multimodal Agricultural Diagnostics**

This project benchmarks two diagnostic pipelines on visually ambiguous crop-disease images:

- **System A (baseline):** single-pass Retrieval-Augmented Generation (RAG).
- **System B (experimental):** a multi-agent **Actor–Critic reflection loop** built with LangGraph.

The goal is to measure whether the reflection loop reduces hallucinations (RQ1), at what
latency cost (RQ2), and whether it correctly rejects out-of-scope queries (RQ3).

## Status

The full benchmark ran on 2026-09-20 (600 diagnoses). Reflection gave **no measurable
accuracy gain at 2.79× the mean latency**. RQ3 was inconclusive because both systems
rejected every out-of-scope query.

These results are **provisional**: the LLM judge has not yet been validated against human
labels, and it is the same model as the Actor and Critic. See the
[thesis](docs/report/thesis.md) for full results and [PROGRESS.md](PROGRESS.md) for what's next.

---

## Architecture

```
Image + query
   ├──────────────► System A: retrieve → diagnose (one pass)
   │
   └──────────────► System B: ACTOR (retrieve+diagnose)
                              → CRITIC (find modality contradictions)
                              → refine & loop (max 3) → final diagnosis
```

Both systems share the **same Actor model, base prompt, retriever, and knowledge base**.
The *only* difference is the Critic + reflection loop, so the comparison isolates the
effect of reflection. [docs/flow.md](docs/flow.md) covers the details.

---

## Project layout

```
.
├── cli.py                  # single entry point for every step
├── Makefile                # shortcuts (make ingest, make verify, …)
├── AGENTS.md               # instructions for coding agents (shared by all)
├── CLAUDE.md, GEMINI.md    # one-line files that import AGENTS.md
├── PROGRESS.md             # status, checklist, log
├── .agents/skills/         # shared agent skills (.claude/skills links here)
├── config/                 # models, paths, loop cap
├── data/
│   ├── images/             # test images (gitignored; fetch-images)
│   ├── ground_truth_pool.csv  # 500 candidate cases
│   ├── ground_truth.csv    # the 100 benchmark cases, generated from the pool
│   └── knowledge_base/     # extension-service PDFs (gitignored; fetch-kb)
├── docs/                   # proposal and thesis (Markdown + PDF), flow, plans
├── prompts/                # Actor and Critic prompts, judge rubric
├── src/
│   ├── llm/                # Gemini client + embeddings (via LangChain)
│   ├── rag/                # fetch, curate, ingest, retrieve
│   ├── systems/            # baseline.py (A) · reflection/ (B)
│   └── app/                # Streamlit demo
├── eval/                   # preflight, pilot, benchmark, metrics, judge validation, plots
├── tests/                  # mocked smoke test, harness check
└── notebooks/
```

---

## Setup

### Option A — Docker (recommended; live reload)

```bash
cp .env.example .env          # add your GEMINI_API_KEY
docker compose up app         # demo at http://localhost:8501, auto-reloads on edits
```

Run the pipeline steps in the same image (prefix any `cli.py` command):

```bash
docker compose run --rm app python cli.py ingest
docker compose run --rm app python cli.py benchmark
# or:  make ingest PY="docker compose run --rm app python"
```

The project is bind-mounted into the container, so any source edit on the host
immediately re-runs the Streamlit app (`--server.runOnSave`, poll watcher).

### Option B — local venv

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then add your GEMINI_API_KEY
```

## Usage — one command surface

Every step runs through `cli.py` (or the matching `make` target):

```bash
python cli.py --help            # list all commands
python cli.py <command> [args]
```

## Build order (validate each step before the next)

Steps marked 💲 call the paid Gemini API.

| Step | Command | Make | Gate |
|---|---|---|---|
| 1. Get the images | `python cli.py fetch-images` | `make fetch` | |
| 2. Get the PDFs | `python cli.py fetch-kb` | `make kb` | |
| 3. Build the index 💲 | `python cli.py ingest` | `make ingest` | |
| 4. Inspect retrieval 💲 | `python cli.py retrieve "query"` | `make retrieve Q=…` | **relevant passages** |
| 5. Readiness check | `python cli.py check` | `make check` | **key + PDFs + index + images** |
| 6. One diagnosis 💲 | `python cli.py diagnose <img> --system a\|b` | `make diagnose IMG=… SYS=b` | |
| 7. Label a subset 💲 | `python cli.py make-validation-subset` | `make subset` | humans then label the claims |
| 8. Validate the judge | `python cli.py validate-judge` | `make validate` | **Cohen's κ ≥ 0.60** |
| 9. Project the cost 💲 | `python cli.py pilot` | `make pilot` | **cost approved** |
| 10. Full benchmark 💲 | `python cli.py benchmark --workers 4` | `make benchmark` | |
| 11. Figures | `python cli.py plots` | `make plots` | |
| 12. Demo 💲 | `python cli.py demo` | `make demo` / `make up` | |

`ground_truth.csv` is already committed; `make curate` regenerates it from the pool. An
interrupted benchmark resumes when you run the same command again. Move its results file aside
before running with different prompts or data.

### Running on Claude Opus 5.6

Add `--model claude-opus-5-6` to `check`, `diagnose`, `pilot`, `benchmark` or `plots` to run both
systems through your Claude subscription. It needs [Claude Code](https://code.claude.com/docs)
installed and signed in, so it does not work inside the Docker image. A Gemini key is still needed
for search and scoring. See the [plan](docs/plans/second-model.md).

## Checks

`make verify` compiles the code, runs the mocked tests, and checks the agent files and
documentation links. It is free and needs no API key.

## Documents

| | Markdown | PDF |
|---|---|---|
| Proposal | [proposal.md](docs/proposal/proposal.md) | [proposal.pdf](docs/proposal/proposal.pdf) |
| Thesis report | [thesis.md](docs/report/thesis.md) | [thesis.pdf](docs/report/thesis.pdf) |

After editing `thesis.md`, run `make report` to rebuild its PDF (needs Chrome and internet
access). Everything else is listed in [docs/README.md](docs/README.md).

## Working with coding agents

[AGENTS.md](AGENTS.md) is the single source of instructions, and skills live in `.agents/skills/`.

| Agent | Instructions | Skills |
|---|---|---|
| Codex, opencode, Cursor | `AGENTS.md`, read directly | `.agents/skills/` |
| Antigravity, Gemini CLI | `GEMINI.md`, imports `@AGENTS.md` | `.agents/skills/` |
| Claude Code | `CLAUDE.md`, imports `@AGENTS.md` | `.claude/skills` → `.agents/skills` |

For another agent that needs its own filename, add a file that imports
`@AGENTS.md` (or a symlink if it has no imports) and list it in `tests/check_harness.py`. Antigravity reads both `AGENTS.md` and `GEMINI.md`, so it may load the
same rules twice; if that matters, delete `GEMINI.md` and its entry in the checker. On Windows, enable Git symlinks (`core.symlinks=true`).
