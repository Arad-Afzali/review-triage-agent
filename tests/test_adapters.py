"""Adapter-level tests. OllamaAdapter's own network call is never exercised -
Ollama is not installed on this machine and there is no API key - so its test
here only checks construction/attributes and is skipped outright if
`requests` (an explicit SPEC.md dependency) isn't even installed."""

from __future__ import annotations

import pytest

from triage.adapters.fake import FakeAdapter, extract_review_id
from triage.agent import build_user_prompt
from triage.types import Review


def test_extract_review_id_from_agent_built_prompt():
    review = Review(id="abc-123", title="t", body="b")
    prompt = build_user_prompt(review)
    assert extract_review_id(prompt) == "abc-123"


def test_extract_review_id_returns_none_when_absent():
    assert extract_review_id("title: t\nbody: b\n") is None


def test_fake_adapter_records_calls():
    adapter = FakeAdapter(responses={"1": "{}"})
    adapter.complete("sys", "review_id: 1\ntitle: t\nbody: b\n", seed=5, temperature=0.2)
    assert len(adapter.calls) == 1
    assert adapter.calls[0]["review_id"] == "1"
    assert adapter.calls[0]["seed"] == 5
    assert adapter.calls[0]["temperature"] == 0.2


def test_fake_adapter_malformed_mode_overrides_responses():
    adapter = FakeAdapter(responses={"1": "good json"}, malformed_ids={"1"}, malformed_text="garbage")
    result = adapter.complete("sys", "review_id: 1\n")
    assert result == "garbage"


def test_fake_adapter_raises_on_unwired_id_with_no_default():
    adapter = FakeAdapter(responses={})
    with pytest.raises(KeyError):
        adapter.complete("sys", "review_id: unknown\n")


def test_fake_adapter_default_response_used_when_id_not_wired():
    adapter = FakeAdapter(responses={}, default_response='{"defect_signal": false}')
    result = adapter.complete("sys", "review_id: unknown\n")
    assert result == '{"defect_signal": false}'


def test_ollama_adapter_pins_model_name_and_version():
    requests = pytest.importorskip("requests")  # noqa: F841 - just checking availability
    from triage.adapters.ollama import OllamaAdapter

    adapter = OllamaAdapter(model="qwen2.5:7b-instruct-q4_K_M")
    assert adapter.name == "ollama:qwen2.5:7b-instruct-q4_K_M"
    assert adapter.version == "qwen2.5:7b-instruct-q4_K_M"
    assert adapter.base_url == "http://localhost:11434"
