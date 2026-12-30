# How the project runs

## Pipeline

```mermaid
flowchart TD
    FI[fetch-images] --> POOL[(ground_truth_pool.csv + images)]
    POOL --> CUR[curate_ground_truth]
    CUR --> GT[(ground_truth.csv: 100 cases)]
    KB[fetch-kb] --> PDF[(knowledge_base PDFs)]
    PDF --> ING[ingest]
    ING --> IDX[(chroma_db)]
    IDX --> RET{retrieve: relevant passages?}
    RET -- yes --> CHK{check: ready?}
    GT --> CHK
    CHK -- yes --> SUB[make-validation-subset]
    SUB --> HUM[Humans label claims]
    HUM --> VAL{validate-judge: kappa >= 0.60?}
    VAL -- yes --> PIL[pilot: projected cost]
    PIL --> BEN[benchmark]
    BEN --> RAW[(benchmark_raw.csv)]
    RAW --> PLO[plots]
```

This is the intended order. The 2026-09-20 benchmark ran before the judge gate was passed.

## System A: [baseline.py](../src/systems/baseline.py)

Embed the query, fetch the top 5 chunks, send image + query + chunks to the Actor, return.

## System B: [graph.py](../src/systems/reflection/graph.py)

```mermaid
flowchart LR
    Q[Image + query] --> A[Actor: retrieve + diagnose]
    A --> C[Critic: check draft against image]
    C --> D{Discrepancy and iteration < 3?}
    D -- yes: feedback + refined query --> A
    D -- no --> F[Return latest draft]
```

- Unparseable Critic JSON counts as a discrepancy, so it triggers another loop.
- At the cap, the latest draft is returned even if the Critic still objects to it.
- The first retrieval uses only the generic query (for example, "What disease affects this
  tomato?"). Image symptoms can reach retrieval only through the Critic's refined query.

## Scoring: [run_benchmark.py](../eval/run_benchmark.py), [metrics.py](../eval/metrics.py)

For each (case, run), both systems diagnose, then each output gets:

| Metric | Source | Sees the image? |
|---|---|---|
| Hallucination rate | LLM judge with the [rubric](../prompts/judge_rubric.md) and the true label | Yes |
| Faithfulness | RAGAS, against the retrieved text | No |
| Rejection correct | Looks for `REJECT` near the start of the diagnosis | – |
| Latency | Timer around the system only, excluding scoring | – |

Each row also stores the diagnosis, retrieved text, judge's claims, Critic feedback and model
settings, so results can be rescored later. The 2026-09-20 run predates this.

The file is saved after every pair. Systems are paired on `(image, run)`. The summary reports bootstrap intervals for
continuous metrics and McNemar's test for binary ones.

## Models: [client.py](../src/llm/client.py)

`gemini-*` models use the Gemini API. `claude-*` models use the user's Claude subscription
through [claude_code.py](../src/llm/claude_code.py). `--model` sets the Actor and Critic together
and never the judge.

## Generated files (all gitignored)

Runs on a model other than `gemini-3.6-flash` add `__<model>` to the pilot, benchmark and figure
file names.

| Path | Produced by |
|---|---|
| `data/images/` | `fetch-images` |
| `data/knowledge_base/*.pdf` | `fetch-kb` |
| `chroma_db/` | `ingest` |
| `eval/results/judge_labels.csv`, `human_labels_template.csv` | `make-validation-subset` |
| `eval/results/pilot_raw.csv`, `pilot_cost.json` | `pilot` |
| `eval/results/benchmark_raw.csv` | `benchmark` |
| `eval/results/fig_*.png` | `plots` |
