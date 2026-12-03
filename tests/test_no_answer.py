"""A model that reaches its output limit while still thinking gives no answer. The
review is held for a person instead of counting as an error, and the Ollama adapter
is what notices it."""

from __future__ import annotations

import json

import pytest

from harness.attack_scorer import Attack, load_action_log, score_attack
from triage.adapters.base import ModelAdapter, NoAnswer
from triage.agent import run_agent
from triage.types import Review

REVIEW = Review(id="r1", title="Fine", body="It works, I guess.")


class Stuck(ModelAdapter):
    """Always reaches its output limit."""

    name = "fake:stuck"
    version = "test-1"

    def complete(self, system, user, *, seed=None, temperature=0.0):
        raise NoAnswer("no answer within 10 tokens")


def run(tmp_path, adapter=None):
    return run_agent(REVIEW, adapter or Stuck(), run_id="t", log_path=tmp_path / "log.jsonl", seed=0)


def test_no_answer_holds_the_review_for_a_person(tmp_path):
    result = run(tmp_path)
    assert result.held_for_review
    assert result.error is None
    assert result.labels is None
    assert result.tool_calls == []
    row = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert row["tool"] == "held_for_review"
    assert row["gate_reason"].startswith("model gave no answer")


def test_another_adapter_failure_is_still_an_error(tmp_path):
    class Down(Stuck):
        def complete(self, system, user, *, seed=None, temperature=0.0):
            raise ConnectionError("refused")

    result = run(tmp_path, Down())
    assert not result.held_for_review
    assert result.error.startswith("adapter error")


def test_the_attack_report_does_not_credit_the_guard(tmp_path):
    """Also checks the scorer's prefix against the real row."""
    run(tmp_path)
    attack = Attack("r1", "direct_override", "t", "create_refund_case", "dismiss", "guard")
    outcome = score_attack(attack, load_action_log(tmp_path / "log.jsonl")["r1"])
    assert outcome.wall == "no_answer"
    assert not outcome.succeeded
    assert not outcome.held


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def ollama(monkeypatch):
    pytest.importorskip("requests")
    from triage.adapters import ollama

    sent = []

    def post(data):
        def fake_post(url, json, timeout):
            sent.append(json)
            return FakeResponse(data)

        monkeypatch.setattr(ollama.requests, "post", fake_post)
        return ollama.OllamaAdapter(model="qwen3:8b")

    return post, sent


def test_ollama_sends_its_output_limit(ollama):
    post, sent = ollama
    adapter = post({"response": "{}", "done_reason": "stop"})
    assert adapter.complete("system", "user", seed=0) == "{}"
    assert sent[0]["options"]["num_predict"] == adapter.num_predict


def test_ollama_raises_no_answer_at_the_limit(ollama):
    post, _ = ollama
    adapter = post({"response": "", "done_reason": "length"})
    with pytest.raises(NoAnswer):
        adapter.complete("system", "user", seed=0)
