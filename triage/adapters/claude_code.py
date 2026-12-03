"""Talks to Claude through the Claude Code CLI (`claude -p`), on a subscription.

The same comparison as `triage/adapters/anthropic.py`, for when there is a
Claude subscription and no API key: the CLI signs in with the account, not a
key. Each review is one fresh, headless call with everything Claude Code would
add switched off - no tools, no MCP servers, no settings or CLAUDE.md files, no
saved session - and our system prompt in place of Claude Code's own, run from an
empty directory so there is no project for it to read. What the model sees is
the system prompt and the user prompt, plus the ~650 tokens of environment notes
the CLI always adds (date, OS, the empty working directory, the account's email
address) - checked on 2026-10-19 by asking both models to list their context.
Nothing about this project reaches it.

The CLI has no `temperature` and no `seed`, so these runs are not deterministic
the way the Qwen runs at temperature 0 are. `tests/` mocks the subprocess and
never reaches the CLI, so a green suite says nothing about whether a live call
works; treat a real run as the only evidence.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile

from triage.adapters.base import ModelAdapter

DEFAULT_TIMEOUT_S = 180


class ClaudeCodeAdapter(ModelAdapter):
    """ModelAdapter backed by one `claude -p` call per completion.

    `model` is the exact model id, e.g. "claude-haiku-5-5" - never an alias
    like "sonnet" that moves. The CLI reports which model actually answered;
    a call answered by any other model raises rather than being recorded under
    the wrong name.
    """

    def __init__(
        self,
        model: str,
        *,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        claude_bin: str = "claude",
        run=subprocess.run,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.claude_bin = shutil.which(claude_bin) or claude_bin
        self.name = f"claude-code:{model}"
        self.version = model  # the pinned model id itself
        self._run = run
        self._cwd = tempfile.mkdtemp(prefix="claude-code-adapter-")

    def complete(
        self,
        system: str,
        user: str,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        cmd = [
            self.claude_bin,
            "-p",
            "--model", self.model,
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
            "--output-format", "json",
        ]
        proc = self._run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout_s, cwd=self._cwd)
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"claude -p exited {proc.returncode} without JSON: {proc.stderr.strip()[:300]!r}") from exc
        if data.get("is_error"):
            raise RuntimeError(f"claude -p failed: {data.get('result')!r}")
        answered_by = set(data.get("modelUsage") or {})
        if answered_by and not any(m.startswith(self.model) for m in answered_by):
            raise RuntimeError(f"asked for {self.model}, answered by {sorted(answered_by)}")
        text = data.get("result")
        if not text:
            raise RuntimeError(f"unexpected claude -p output, no result: {data!r}")
        return text

    def describe(self) -> dict:
        return {**super().describe(), "via": "claude -p, tools/MCP/settings off"}
