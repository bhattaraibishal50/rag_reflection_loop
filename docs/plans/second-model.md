# Plan: repeat the experiment on Claude Opus 5.6

**Goal:** see whether "reflection gives no measurable gain" holds beyond Gemini 3.6 Flash. This
is a separate experiment. It does not replace the thesis results or the
[judge validation](judge-validation.md).

**Same as before:** cases, PDFs, prompts, retriever, iteration cap and the Gemini judge.
**Changed, for both systems:** the Actor and Critic model.

## Status

The code is ready. On 2026-12-30 a live check made 5 Opus calls through a Pro plan: System A
rejected a corn leaf shown with a tomato question, and System B ran two Actor–Critic rounds with
valid Critic JSON. It used a stand-in for the search index, so it says nothing about accuracy.
The pilot and the benchmark have not been run.

## Steps

1. `python cli.py check --model claude-opus-5-6` reports READY. Besides the Claude login, it
   needs `GEMINI_API_KEY` and an index, because search and scoring still use Gemini.
2. `python cli.py pilot 8 --model claude-opus-5-6 --runs 1` shows time, tokens and plan use.
3. Decide from the pilot whether the plan can carry the full run.
4. `python cli.py benchmark --model claude-opus-5-6 --runs 1`. At a plan limit it stops and keeps
   finished work; run the same command after the reset.
5. `python cli.py plots --model claude-opus-5-6`.

Results go to `eval/results/*__claude-opus-5-6.*`, apart from the Gemini files.

## State these when reporting

- **No temperature.** Gemini used 0.2 (Actor) and 0.7 (Critic). Opus 5.6 does not accept
  temperature; effort is fixed at `high` for both agents instead.
- **Latency includes starting Claude Code.** Compare A with B on Opus only.
- **The judge is now a different model from the Actor and Critic,** unlike the Gemini run, so
  compare the A–B difference between models and not the absolute rates.
- **One run per case** gives wider intervals than the original three.

## Limits of the plan-use figure

The plan reports use in whole percentages, and other Claude use at the same time is counted.
Avoid using Claude during the pilot, and treat a small pilot's projection as rough.
