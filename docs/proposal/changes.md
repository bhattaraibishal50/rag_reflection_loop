# What changed since the proposal

Compares [proposal.md](proposal.md) with the code and the [thesis](../report/thesis.md).

| Topic | Proposed | Done | In thesis? |
|---|---|---|---|
| Actor model | Gemini 1.5 Pro | Gemini 3.6 Flash | Yes, §3.2 |
| Retrieval | Vertex AI Search, called by the Actor as a search tool | Local Chroma index, queried automatically before each diagnosis | Yes, §3.2 |
| Embeddings | Text-Embedding-004 | `gemini-embedding-001` | Yes, §3.2 |
| Knowledge base | FAO handbooks, agronomy handbooks, extension manuals | 11 US extension-service PDFs | Yes, §3.2 |
| Test images | PlantVillage with MIRAGE (abstract) or the Tomato Leaf Dataset (methodology) | PlantVillage only | Yes, §3.2 |
| Timeline | December 2025 to February 2026 | Benchmark ran 2026-09-20 | No |

**Unchanged:** the System A vs System B comparison, LangGraph loop, 100 cases, 20% cross-domain
share, and the three measures (hallucination rate, faithfulness, latency).

**Added later:** 3 runs per case, the 3-iteration cap, rejection accuracy as its own measure
(RQ3), significance tests, and the requirement to validate the LLM judge against humans.

**Reference error in the proposal:** *Agentic AI for smart and sustainable precision agriculture*
is by Srinivasu et al., not Zhang et al. The thesis cites it correctly.

**Expectation against result:** the proposal expected reflection to "significantly reduce the
rate of critical diagnostic errors" at some latency cost. The benchmark found the latency cost
but no measurable reduction in hallucinations.
