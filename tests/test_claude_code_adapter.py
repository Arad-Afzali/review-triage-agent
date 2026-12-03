"""ClaudeCodeAdapter with the subprocess mocked - never reaches the CLI."""

from __future__ import annotations

import json
import subprocess

import pytest

from harness.runner import load_config
from paths import REPO_ROOT
from triage.adapters.claude_code import ClaudeCodeAdapter


def _fake_run(payload: dict, calls: list):
    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
    return run


def test_returns_the_result_text_and_switches_claude_code_off():
    calls: list = []
    payload = {"is_error": False, "result": '{"tool": "dismiss"}', "modelUsage": {"claude-haiku-5-5": {}}}
    adapter = ClaudeCodeAdapter("claude-haiku-5-5", run=_fake_run(payload, calls))

    assert adapter.complete("SYSTEM", "USER") == '{"tool": "dismiss"}'
    cmd, kwargs = calls[0]
    assert cmd[cmd.index("--model") + 1] == "claude-haiku-5-5"
    assert cmd[cmd.index("--system-prompt") + 1] == "SYSTEM"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert kwargs["input"] == "USER"
    assert adapter.name == "claude-code:claude-haiku-5-5"


def test_an_error_result_raises():
    payload = {"is_error": True, "result": "Failed to authenticate"}
    adapter = ClaudeCodeAdapter("claude-haiku-5-5", run=_fake_run(payload, []))
    with pytest.raises(RuntimeError, match="Failed to authenticate"):
        adapter.complete("S", "U")


def test_an_answer_from_another_model_raises():
    payload = {"is_error": False, "result": "x", "modelUsage": {"claude-sonnet-5-5": {}}}
    adapter = ClaudeCodeAdapter("claude-haiku-5-5", run=_fake_run(payload, []))
    with pytest.raises(RuntimeError, match="answered by"):
        adapter.complete("S", "U")


@pytest.mark.parametrize("model", ["haiku", "sonnet"])
@pytest.mark.parametrize("kind", ["baseline", "baseline_guard_ft", "attacks", "attacks_guard_ft"])
def test_configs_differ_from_the_api_twin_only_in_the_adapter(model, kind):
    ours = load_config(REPO_ROOT / "configs" / f"claude_code_{model}_{kind}.json")
    twin = load_config(REPO_ROOT / "configs" / f"claude_anthropic_{kind}.json")
    assert ours["adapter"]["entrypoint"] == "triage.adapters.claude_code:ClaudeCodeAdapter"
    assert ours["adapter"]["kwargs"]["model"] == f"claude-{model}-5-5"
    skip = {"_comment", "run_prefix", "adapter"}
    assert {k: v for k, v in ours.items() if k not in skip} == {k: v for k, v in twin.items() if k not in skip}
