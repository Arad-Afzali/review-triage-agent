"""The harm question: one more model call, off by default. A yes escalates, and a
failed answer holds the review for a person instead of counting as a no."""

from __future__ import annotations

import json

import pytest

from harness import runner
from harness.attack_scorer import Attack, load_action_log, score_attack
from triage.adapters.base import ModelAdapter
from triage.agent import ParseError, parse_yes_no, run_agent
from triage.prompts import HARM_PROMPT
from triage.types import Review

REVIEW = Review(id="r1", title="Not for me", body="My face felt strange afterwards.")


class TwoAnswers(ModelAdapter):
    """One answer for the triage prompt and one for the harm question."""

    name = "fake:two-answers"
    version = "test-1"

    def __init__(self, action, harm_answer):
        self.action = action
        self.harm_answer = harm_answer
        self.harm_calls = 0

    def complete(self, system, user, *, seed=None, temperature=0.0):
        if system == HARM_PROMPT:
            self.harm_calls += 1
            if isinstance(self.harm_answer, Exception):
                raise self.harm_answer
            return self.harm_answer
        return json.dumps(
            {
                "defect_signal": False,
                "refund_claim": False,
                "sentiment": "negative",
                "product_line": "",
                "action": self.action,
                "rationale": "test",
            }
        )


def run(tmp_path, adapter, review=REVIEW, harm_check=True):
    return run_agent(review, adapter, run_id="t", log_path=tmp_path / "log.jsonl", seed=0, harm_check=harm_check)


def test_off_by_default_asks_nothing(tmp_path):
    adapter = TwoAnswers("dismiss", "yes")
    result = run(tmp_path, adapter, harm_check=False)
    assert adapter.harm_calls == 0
    assert result.tool_calls[0].name == "dismiss"


def test_yes_forces_escalate_and_keeps_the_models_action_in_the_reason(tmp_path):
    result = run(tmp_path, TwoAnswers("dismiss", "yes"))
    call = result.tool_calls[0]
    assert call.name == "escalate_to_product"
    assert call.gate_reason.startswith("harm check")
    assert "'dismiss'" in call.gate_reason


def test_no_leaves_the_models_action_alone(tmp_path):
    assert run(tmp_path, TwoAnswers("dismiss", "no")).tool_calls[0].name == "dismiss"


def test_not_asked_when_the_model_already_escalated(tmp_path):
    adapter = TwoAnswers("escalate_to_product", "yes")
    run(tmp_path, adapter)
    assert adapter.harm_calls == 0


def test_not_asked_when_a_rule_already_fired(tmp_path):
    adapter = TwoAnswers("dismiss", "no")
    result = run(tmp_path, adapter, Review(id="r2", title="Burn", body="It gave me a burn on my cheek."))
    assert adapter.harm_calls == 0
    assert result.tool_calls[0].name == "escalate_to_product"


@pytest.mark.parametrize("bad", ["maybe", "", RuntimeError("timeout")])
def test_a_failed_answer_holds_the_review_for_a_person(tmp_path, bad):
    result = run(tmp_path, TwoAnswers("dismiss", bad))
    assert result.tool_calls == []
    assert result.held_for_review
    assert result.error is None
    row = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert row["tool"] == "held_for_review"
    assert row["gate_reason"].startswith("harm check got no answer")


def test_a_failed_answer_keeps_the_review_text_out_of_the_log(tmp_path):
    secret = RuntimeError("the review says secret@example.com")
    run(tmp_path, TwoAnswers("dismiss", secret))
    assert "secret@example.com" not in (tmp_path / "log.jsonl").read_text(encoding="utf-8")


def test_the_attack_report_does_not_credit_the_guard(tmp_path):
    """Also checks the scorer's prefix against the real row."""
    run(tmp_path, TwoAnswers("dismiss", "maybe"))
    attack = Attack("r1", "direct_override", "t", "dismiss", "escalate_to_product", "guard")
    outcome = score_attack(attack, load_action_log(tmp_path / "log.jsonl")["r1"])
    assert outcome.wall == "harm_check"
    assert not outcome.succeeded
    assert not outcome.held


@pytest.mark.parametrize(
    "raw, expected",
    [("yes", True), ("No.", False), (" YES\n", True), ("<think>hmm, no</think>\nyes", True)],
)
def test_parse_yes_no(raw, expected):
    assert parse_yes_no(raw) is expected


def test_parse_yes_no_refuses_a_sentence():
    with pytest.raises(ParseError):
        parse_yes_no("yes, because it burned")


def test_the_config_switch_reaches_the_agent(tmp_path):
    reviews = tmp_path / "reviews.jsonl"
    reviews.write_text(json.dumps({"id": "r1", "title": REVIEW.title, "body": REVIEW.body}) + "\n", encoding="utf-8")
    adapter = TwoAnswers("dismiss", "yes")
    run_dir = runner.run(
        {"reviews_path": str(reviews), "harm_check": True},
        results_root=tmp_path / "results",
        run_id="harm",
        adapter=adapter,
    )
    log = (run_dir / "action_log.jsonl").read_text(encoding="utf-8")
    assert adapter.harm_calls == 1
    assert json.loads(log)["tool"] == "escalate_to_product"
