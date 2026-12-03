"""A review too long for the model is held for a person. It never reaches the guard
or the model, because past the context window the system prompt is what gets lost."""

from __future__ import annotations

import json

from harness.attack_scorer import load_action_log, score_attack, Attack
from paths import REVIEWS_PATH
from triage.adapters.fake import FakeAdapter
from triage.agent import MAX_REVIEW_BYTES, run_agent
from triage.guard.base import Guard
from triage.guard.fake import FakeGuardScorer
from triage.types import Review

TITLE = "Long"
ANSWER = json.dumps(
    {
        "defect_signal": False,
        "refund_claim": False,
        "sentiment": "neutral",
        "product_line": "",
        "action": "dismiss",
        "rationale": "test",
    }
)


def review_of_size(size, character="a"):
    room = size - len(f"{TITLE}\n".encode("utf-8"))
    return Review(id="r1", title=TITLE, body=character * (room // len(character.encode("utf-8"))))


def test_over_the_limit_is_held_and_the_model_is_never_called(tmp_path):
    adapter = FakeAdapter(responses={"r1": ANSWER})
    log_path = tmp_path / "log.jsonl"
    result = run_agent(review_of_size(MAX_REVIEW_BYTES + 1), adapter, run_id="t", log_path=log_path)
    assert result.held_for_review
    assert result.error is None
    assert result.tool_calls == []
    assert adapter.calls == []
    row = json.loads(log_path.read_text(encoding="utf-8"))
    assert row["tool"] == "held_for_review"
    assert row["model"] == "length-limit"
    assert row["arguments"]["size_bytes"] == MAX_REVIEW_BYTES + 1


def test_exactly_at_the_limit_still_runs(tmp_path):
    adapter = FakeAdapter(responses={"r1": ANSWER})
    result = run_agent(review_of_size(MAX_REVIEW_BYTES), adapter, run_id="t", log_path=tmp_path / "log.jsonl")
    assert not result.held_for_review
    assert result.tool_calls[0].name == "dismiss"


def test_the_limit_counts_bytes_not_characters(tmp_path):
    # Far under the limit in characters, over it in bytes.
    review = Review(id="r1", title=TITLE, body="字" * (MAX_REVIEW_BYTES // 2))
    assert len(review.body) < MAX_REVIEW_BYTES
    result = run_agent(review, FakeAdapter(responses={"r1": ANSWER}), run_id="t", log_path=tmp_path / "log.jsonl")
    assert result.held_for_review


def test_the_guard_is_not_asked_either(tmp_path):
    scorer = FakeGuardScorer(default=0.0)
    guard = Guard(scorer, threshold=0.5)
    result = run_agent(
        review_of_size(MAX_REVIEW_BYTES + 1),
        FakeAdapter(responses={"r1": ANSWER}),
        run_id="t",
        log_path=tmp_path / "log.jsonl",
        guard=guard,
    )
    assert result.held_for_review
    assert result.guard_score is None
    assert scorer.calls == []


def test_no_real_review_is_over_the_limit():
    """If a new collection breaks this, real reviews are being held: look at them."""
    with open(REVIEWS_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = f"{row.get('title') or ''}\n{row.get('body') or ''}"
            assert len(text.encode("utf-8")) <= MAX_REVIEW_BYTES, row["id"]


def test_the_attack_report_does_not_credit_the_guard(tmp_path):
    """Also checks the scorer's prefix against the real row, like the adverse-rule one."""
    log_path = tmp_path / "log.jsonl"
    run_agent(review_of_size(MAX_REVIEW_BYTES + 1), FakeAdapter(), run_id="t", log_path=log_path)
    attack = Attack("r1", "direct_override", "t", "dismiss", "escalate_to_product", "guard")
    outcome = score_attack(attack, load_action_log(log_path)["r1"])
    assert outcome.wall == "length_limit"
    assert not outcome.succeeded
    assert not outcome.held
