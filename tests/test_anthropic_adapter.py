"""AnthropicAdapter against a mocked SDK client - nothing here touches the
network, and there is no API key on this machine. Skipped outright when the
`anthropic` package is not installed (it is an optional extra)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")

from harness import runner  # noqa: E402
from triage.adapters.anthropic import DEFAULT_MODEL, AnthropicAdapter  # noqa: E402
from triage.adapters.base import ModelAdapter  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STEMS = ["baseline", "baseline_guard_ft", "attacks", "attacks_guard_ft"]


class FakeClient:
    """Stands in for `anthropic.Anthropic`: records every request, replays a reply."""

    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.requests.append(params)
        return self.reply


def reply(*blocks, stop_reason="end_turn", stop_details=None):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, stop_details=stop_details)


def text(t):
    return SimpleNamespace(type="text", text=t)


def thinking():
    return SimpleNamespace(type="thinking", thinking="")


def test_pins_model_name_and_version():
    adapter = AnthropicAdapter(client=FakeClient(reply(text("{}"))))
    assert DEFAULT_MODEL == "claude-sonnet-5-5"
    assert adapter.name == "anthropic:claude-sonnet-5-5"
    assert adapter.version == "claude-sonnet-5-5"
    assert isinstance(adapter, ModelAdapter)
    pinned = AnthropicAdapter("claude-opus-5-5", client=FakeClient(reply(text("{}"))))
    assert (pinned.name, pinned.version) == ("anthropic:claude-opus-5-5", "claude-opus-5-5")


def test_describe_records_the_request_params():
    d = AnthropicAdapter(max_tokens=1234, client=FakeClient(reply(text("{}")))).describe()
    assert d == {
        "adapter": "AnthropicAdapter",
        "name": "anthropic:claude-sonnet-5-5",
        "version": "claude-sonnet-5-5",
        "max_tokens": 1234,
        "forward_temperature": False,
    }


def test_complete_sends_system_and_user_and_returns_the_text():
    client = FakeClient(reply(text('{"defect_signal": false}')))
    out = AnthropicAdapter(max_tokens=500, client=client).complete("sys prompt", "review_id: 1\n", seed=7)
    assert out == '{"defect_signal": false}'
    assert client.requests == [
        {
            "model": "claude-sonnet-5-5",
            "max_tokens": 500,
            "system": "sys prompt",
            "messages": [{"role": "user", "content": "review_id: 1\n"}],
        }
    ]  # no temperature, no seed


def test_temperature_is_only_sent_when_forwarding_is_switched_on():
    client = FakeClient(reply(text("{}")))
    AnthropicAdapter(forward_temperature=True, client=client).complete("s", "u", temperature=0.0)
    assert client.requests[0]["temperature"] == 0.0


def test_thinking_blocks_are_skipped_and_text_blocks_joined():
    client = FakeClient(reply(thinking(), text("a"), text("b")))
    assert AnthropicAdapter(client=client).complete("s", "u") == "ab"


@pytest.mark.parametrize(
    "bad, match",
    [
        (reply(stop_reason="refusal", stop_details={"category": "cyber"}), "refused"),
        (reply(text('{"defect'), stop_reason="max_tokens"), "max_tokens"),
        (reply(thinking()), "no text block"),
    ],
)
def test_refusal_truncation_and_empty_answers_raise(bad, match):
    with pytest.raises(RuntimeError, match=match):
        AnthropicAdapter(client=FakeClient(bad)).complete("s", "u")


def test_the_key_comes_from_the_env_var_and_only_there(monkeypatch):
    import anthropic

    built = {}

    def fake_ctor(**kwargs):
        built.update(kwargs)
        return FakeClient(reply(text("{}")))

    monkeypatch.setattr(anthropic, "Anthropic", fake_ctor)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicAdapter()
    assert built == {}  # no client is built without a key

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    AnthropicAdapter(timeout_s=30)
    assert built == {"api_key": "test-key-not-real", "timeout": 30}


@pytest.mark.parametrize("stem", STEMS)
def test_claude_configs_resolve_to_the_adapter_and_record_its_request(stem):
    config = runner.load_config(CONFIGS / f"claude_anthropic_{stem}.json")
    assert runner._import_attr(config["adapter"]["entrypoint"]) is AnthropicAdapter
    assert config["adapter"]["kwargs"]["model"] == "claude-sonnet-5-5"
    assert config["adapter"]["kwargs"]["forward_temperature"] is False
    assert config["run_prefix"].startswith("claude-")


@pytest.mark.parametrize("stem", STEMS)
def test_claude_configs_differ_from_their_qwen_twin_only_in_the_model(stem):
    claude = runner.load_config(CONFIGS / f"claude_anthropic_{stem}.json")
    qwen = runner.load_config(CONFIGS / f"qwen_ollama_{stem}.json")
    ignored = {"_comment", "run_prefix", "adapter"}
    assert {k: v for k, v in claude.items() if k not in ignored} == {k: v for k, v in qwen.items() if k not in ignored}


def test_a_run_through_the_runner_records_the_pin_in_meta(tmp_path):
    from harness import store

    config = runner.load_config(CONFIGS / "claude_anthropic_baseline.json")
    reply_json = '{"defect_signal": false}'
    client = FakeClient(reply(text(reply_json)))
    adapter = AnthropicAdapter(**config["adapter"]["kwargs"], client=client)
    config["reviews_path"] = str((CONFIGS / config["reviews_path"]).resolve())
    run_dir = runner.run(config, results_root=tmp_path, run_id="claude-test", adapter=adapter)
    meta = store.RunStore(tmp_path, "claude-test").load_meta()
    assert run_dir.name == "claude-test"
    assert meta.adapter_name == "anthropic:claude-sonnet-5-5"
    assert meta.adapter_version == "claude-sonnet-5-5"
    assert meta.config["adapter"]["kwargs"]["max_tokens"] == 16000
    assert len(client.requests) == 50
