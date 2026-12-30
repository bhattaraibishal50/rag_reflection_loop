"""Tests for running the experiment on Claude through a subscription. Free: a stand-in
`claude` program replaces the real one, and the benchmark uses fake systems and scores.

Run:  python tests/test_claude_support.py      (or: make claude-test)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config.config import cfg  # noqa: E402
from eval import pilot, run_benchmark  # noqa: E402
from src.llm import claude_code, client  # noqa: E402

OPUS = "claude-opus-5-6"

# Records what it was given, then answers in Claude Code's stream-json format.
FAKE_CLAUDE = """#!{python}
import json, os, sys
log = os.environ["FAKE_LOG"]
json.dump({{"args": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.getcwd(),
           "env": sorted(os.environ)}}, open(log, "w"))
mode = os.environ.get("FAKE_MODE", "ok")
status = "rejected" if mode == "limit" else "allowed"
print(json.dumps({{"type": "rate_limit_event", "rate_limit_info": {{"status": status,
    "rateLimitType": "five_hour", "resetsAt": 1798624800,
    "unifiedWindows": {{"five_hour": {{"utilization": 0.25}}, "seven_day": {{"utilization": 0.1}}}}}}}}))
used = "claude-haiku-5-5" if mode == "other_model" else "{model}"
print(json.dumps({{"type": "result", "is_error": mode in ("limit", "error"),
    "result": {{"limit": "You've hit your limit", "error": "Something broke"}}.get(mode, "Diagnosis: Early Blight"),
    "total_cost_usd": 0.04,
    "usage": {{"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 8, "output_tokens": 50}},
    "modelUsage": {{used: {{}}}}}}))
sys.exit(1 if mode in ("limit", "error") else 0)
"""


@contextlib.contextmanager
def settings(**values):
    """Temporarily change fields of the frozen config."""
    old = {k: getattr(cfg, k) for k in values}
    for k, v in values.items():
        object.__setattr__(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            object.__setattr__(cfg, k, v)


class ClaudeClient(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        exe = self.tmp / "claude"
        exe.write_text(FAKE_CLAUDE.format(python=sys.executable, model=OPUS))
        exe.chmod(0o755)
        self.image = self.tmp / "early_blight_answer.jpg"
        self.image.write_bytes(b"jpeg-bytes")
        env = mock.patch.dict(os.environ, {
            "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.tmp / "log.json"), "ANTHROPIC_API_KEY": "must-not-be-used"})
        env.start()
        self.addCleanup(env.stop)
        client.reset_usage()

    def ask(self, mode="ok"):
        with mock.patch.dict(os.environ, {"FAKE_MODE": mode}):
            return client.LLMClient(OPUS, temperature=0.2).generate("SYSTEM", "QUESTION", self.image)

    def sent(self):
        return json.loads((self.tmp / "log.json").read_text())

    def test_claude_model_answers_without_a_gemini_key(self):
        with settings(api_key=""):
            self.assertEqual(self.ask(), "Diagnosis: Early Blight")

    def test_sends_prompt_and_image_but_not_the_file_name(self):
        self.ask()
        sent = self.sent()
        text, image = json.loads(sent["stdin"])["message"]["content"]
        self.assertEqual(text["text"], "QUESTION")
        self.assertEqual(image["source"], {"type": "base64", "media_type": "image/jpeg",
                                           "data": "anBlZy1ieXRlcw=="})
        self.assertNotIn("early_blight_answer", json.dumps(sent["args"]) + sent["stdin"])
        self.assertEqual(sent["args"][sent["args"].index("--system-prompt") + 1], "SYSTEM")

    def test_runs_isolated_from_project_and_api_key(self):
        self.ask()
        sent = self.sent()
        self.assertNotIn("ANTHROPIC_API_KEY", sent["env"])
        self.assertFalse(Path(sent["cwd"]).resolve().is_relative_to(ROOT))
        self.assertEqual(sent["args"][sent["args"].index("--tools") + 1], "")

    def test_effort_is_fixed(self):
        with settings(claude_effort="medium"):
            self.ask()
        args = self.sent()["args"]
        self.assertEqual(args[args.index("--effort") + 1], "medium")

    def test_usage_limit_stops_at_once_with_its_own_error(self):
        with mock.patch.object(client.time, "sleep") as sleep:
            with self.assertRaises(claude_code.UsageLimitReached):
                self.ask("limit")
        sleep.assert_not_called()

    def test_failed_call_is_an_error_not_an_answer(self):
        with self.assertRaisesRegex(RuntimeError, "Something broke"):
            self.ask("error")

    def test_answer_from_another_model_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "claude-haiku-5-5"):
            self.ask("other_model")

    def test_tokens_and_plan_usage_are_recorded(self):
        self.ask()
        self.assertEqual(client.USAGE[OPUS]["input_tokens"], 110)
        self.assertEqual(client.USAGE[OPUS]["output_tokens"], 50)
        self.assertEqual(claude_code.plan_usage(), {"five_hour": 0.25, "seven_day": 0.1})


class Benchmark(unittest.TestCase):
    """Two cases, two runs, fake systems and scores, real result files."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        gt = self.tmp / "gt.csv"
        gt.write_text("image_filename,true_label,crop,case_type,notes\n"
                      "a.jpg,Early Blight,tomato,ambiguous,\nb.jpg,REJECT,corn,cross_domain,Is my potato ill?\n")
        self.enterContext(settings(results_dir=self.tmp / "results", ground_truth_csv=gt,
                                   actor_model=OPUS, critic_model=OPUS))
        self.calls = 0
        self.fail_at = None
        self.error = claude_code.UsageLimitReached("limit")

        def system(name):
            def diagnose(image, query):
                self.calls += 1
                if self.calls == self.fail_at:
                    raise self.error
                return {"system": name, "diagnosis": f"text {self.calls}", "context": "ctx",
                        "iterations": 1, "latency_s": 1.0, "critic_feedback": {"has_discrepancy": False}}
            return mock.Mock(diagnose=diagnose)

        for target, value in {
            "system_a_baseline": system("A_baseline"), "system_b": system("B_reflection"),
            "hallucination_rate": lambda *a, **k: {"hallucination_rate": 0.5, "claims": [{"text": "c", "label": 1}]},
            "faithfulness_score": lambda *a: 0.1}.items():
            self.enterContext(mock.patch.object(run_benchmark, target, value))
        self.enterContext(mock.patch("src.rag.retriever.warm_retriever"))
        self.out = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.out))

    def saved(self):
        return pd.read_csv(self.tmp / "results" / f"benchmark_raw__{OPUS}.csv")

    def test_default_model_keeps_the_original_file_name(self):
        with settings(actor_model="gemini-3.6-flash"):
            self.assertEqual(cfg.results_path("benchmark_raw.csv").name, "benchmark_raw.csv")

    def test_other_model_gets_its_own_file(self):
        run_benchmark.run(runs=1)
        self.assertEqual(len(self.saved()), 4)
        self.assertFalse((self.tmp / "results" / "benchmark_raw.csv").exists())

    def test_text_claims_and_settings_are_saved(self):
        run_benchmark.run(runs=1)
        row = self.saved().iloc[0]
        self.assertTrue(row["diagnosis"].startswith("text"))
        self.assertEqual((row["context"], row["actor_model"], row["judge_model"]), ("ctx", OPUS, cfg.judge_model))
        self.assertEqual(json.loads(row["claims"]), [{"text": "c", "label": 1}])

    def test_usage_limit_keeps_finished_work_and_resumes(self):
        self.fail_at = 4  # second system of the second pair
        run_benchmark.run(runs=2)
        self.assertEqual(self.calls, 4)  # stopped at once
        self.assertEqual(len(self.saved()), 2)
        self.assertIn("same command", self.out.getvalue())
        self.fail_at = None
        run_benchmark.run(runs=2)
        self.assertEqual(self.calls, 4 + 6)  # only the three missing pairs
        self.assertEqual(len(self.saved()), 8)

    def test_one_failed_pair_does_not_end_the_run(self):
        self.fail_at, self.error = 1, ValueError("bad reply")
        run_benchmark.run(runs=1)
        self.assertEqual(len(self.saved()), 2)
        self.assertIn("UNIT FAILED", self.out.getvalue())

    def test_resuming_with_different_settings_is_refused(self):
        run_benchmark.run(runs=1)
        with settings(critic_model="gemini-3.6-flash"), self.assertRaisesRegex(SystemExit, "critic_model"):
            run_benchmark.run(runs=1)

    def test_partial_results_are_labelled(self):
        self.fail_at = 4
        run_benchmark.summarize(run_benchmark.run(runs=1), runs=1)
        self.assertIn("PARTIAL", self.out.getvalue())


class PilotCost(unittest.TestCase):
    def test_model_without_a_price_has_unknown_cost_not_zero(self):
        self.assertIsNone(pilot._cost({OPUS: {"input_tokens": 1000, "output_tokens": 1000}}))

    def test_priced_model_is_still_costed(self):
        self.assertAlmostEqual(
            pilot._cost({"gemini-2.5-flash": {"input_tokens": 1_000_000, "output_tokens": 0}}), 0.30)

    def test_plan_projection_scales_the_measured_share(self):
        self.assertEqual(pilot._plan_projection({"five_hour": 0.10}, {"five_hour": 0.14}, scale=25),
                         {"five_hour": {"pilot": 0.04, "full_run": 1.0}})

    def test_plan_projection_is_unknown_when_the_window_reset(self):
        self.assertEqual(pilot._plan_projection({"five_hour": 0.90}, {"five_hour": 0.02}, scale=25),
                         {"five_hour": None})


class CommandLine(unittest.TestCase):
    def test_model_option_sets_both_agents_but_not_the_judge(self):
        import cli
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("ACTOR_MODEL", "CRITIC_MODEL", "JUDGE_MODEL"):
                os.environ.pop(k, None)
            with mock.patch.object(cli, "_cmd_benchmark") as cmd:
                cli.main(["benchmark", "--model", OPUS, "--runs", "1"])
            self.assertEqual((os.environ["ACTOR_MODEL"], os.environ["CRITIC_MODEL"]), (OPUS, OPUS))
            self.assertNotIn("JUDGE_MODEL", os.environ)
            self.assertEqual(cmd.call_args[0][0].runs, 1)


if __name__ == "__main__":
    unittest.main()
