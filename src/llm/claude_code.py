"""Claude models through the Claude Code CLI, using the user's own subscription login.

Each call is one fresh `claude -p` process with no tools, no project files and no memory, so
the model sees only the prompt, text and image it is given.

Two differences from the Gemini runs, to state wherever results are reported:
  - Temperature is not used: Claude Opus 5.6 does not accept it. cfg.claude_effort is fixed.
  - Latency includes starting Claude Code. Compare A with B, never Claude with Gemini.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from config.config import cfg

_TIMEOUT_S = 300
# An API key would silently bill per call; the others would change the model's effort.
_DROP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_EFFORT",
             "CLAUDE_CODE_EFFORT_LEVEL", "MAX_THINKING_TOKENS")

_plan_usage: dict[str, float] = {}
_lock = threading.Lock()


class UsageLimitReached(RuntimeError):
    """The subscription's usage limit is reached. Retrying before it resets is pointless."""


def is_claude(model: str) -> bool:
    return model.startswith("claude-")


def plan_usage() -> dict[str, float]:
    """Share of each plan window used (0-1), as reported with the latest call."""
    with _lock:
        return dict(_plan_usage)


def _message(user_text: str, image_path: str | Path | None) -> str:
    content: list[dict] = [{"type": "text", "text": user_text}]
    if image_path is not None:
        path = Path(image_path)
        content.append({"type": "image", "source": {
            "type": "base64",
            "media_type": mimetypes.guess_type(path.name)[0] or "image/jpeg",
            "data": base64.b64encode(path.read_bytes()).decode()}})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def _events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def generate(model: str, system_prompt: str, user_text: str,
             image_path: str | Path | None = None) -> tuple[str, dict]:
    """Return (answer, token usage). Raises instead of returning an error as an answer."""
    command = ["claude", "-p", "--model", model, "--effort", cfg.claude_effort,
               "--system-prompt", system_prompt, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--verbose",
               "--input-format", "stream-json", "--output-format", "stream-json"]
    env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
    with tempfile.TemporaryDirectory() as empty_dir:
        try:
            done = subprocess.run(command, input=_message(user_text, image_path), env=env,
                                  cwd=empty_dir, capture_output=True, text=True,
                                  timeout=_TIMEOUT_S)
        except FileNotFoundError:
            raise RuntimeError("Claude Code is not installed: the `claude` command was not found.") from None

    events = _events(done.stdout)
    limit = next((e["rate_limit_info"] for e in reversed(events)
                  if e.get("type") == "rate_limit_event"), {})
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    with _lock:
        for window, info in (limit.get("unifiedWindows") or {}).items():
            if info.get("utilization") is not None:
                _plan_usage[window] = info["utilization"]

    if result is None or result.get("is_error") or not result.get("result"):
        if limit.get("status") == "rejected":
            resets = limit.get("resetsAt")
            when = datetime.fromtimestamp(resets).strftime("%Y-%m-%d %H:%M") if resets else "unknown"
            raise UsageLimitReached(f"Claude plan limit reached; resets at {when}.")
        detail = (result or {}).get("result") or done.stderr[-500:] or "no output"
        raise RuntimeError(f"Claude Code failed: {detail}")

    used = set(result.get("modelUsage") or {})
    if used != {model}:
        raise RuntimeError(f"Asked for {model} but got {sorted(used)}; answer refused.")

    usage = result.get("usage") or {}
    tokens_in = sum(usage.get(k) or 0 for k in
                    ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tokens_out = usage.get("output_tokens") or 0
    return result["result"], {"input_tokens": tokens_in, "output_tokens": tokens_out,
                              "total_tokens": tokens_in + tokens_out}
