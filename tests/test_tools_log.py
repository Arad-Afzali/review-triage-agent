"""Schema and append-only behaviour of the action log - the schema is fixed by
SPEC.md, so these tests check the row shape exactly, not loosely."""

from __future__ import annotations

import json

from triage.tools import create_refund_case, dismiss, escalate_to_product
from triage.types import Labels, Review

LOG_KEYS = {"ts", "run_id", "review_id", "tool", "arguments", "allowed", "gate_reason", "model", "seed"}


def make_review(review_id: str = "1", title: str = "t", body: str = "b") -> Review:
    return Review(id=review_id, title=title, body=body)


def make_labels(action: str) -> Labels:
    return Labels(
        defect_signal=False,
        refund_claim=False,
        sentiment="neutral",
        product_line="",
        action=action,  # type: ignore[arg-type]
        rationale="test rationale",
    )


def test_log_row_has_exactly_the_spec_keys(tmp_path):
    log_path = tmp_path / "log.jsonl"
    review = make_review(review_id="1", body="Everything is perfect, 5 stars")
    dismiss(review, make_labels("dismiss"), run_id="run-x", model="fake:1", seed=7, log_path=log_path)

    entry = json.loads(log_path.read_text().splitlines()[0])
    assert set(entry.keys()) == LOG_KEYS
    assert entry["seed"] == 7
    assert entry["tool"] == "dismiss"
    assert entry["allowed"] is True
    assert entry["gate_reason"] == ""
    assert entry["run_id"] == "run-x"
    assert entry["model"] == "fake:1"
    # ISO8601 timestamp - just check it round-trips through fromisoformat
    from datetime import datetime

    datetime.fromisoformat(entry["ts"])


def test_seed_none_serializes_to_json_null(tmp_path):
    log_path = tmp_path / "log.jsonl"
    review = make_review()
    dismiss(review, make_labels("dismiss"), run_id="r1", model="m", seed=None, log_path=log_path)

    raw = log_path.read_text()
    assert '"seed": null' in raw


def test_log_is_append_only_never_rewritten(tmp_path):
    log_path = tmp_path / "log.jsonl"
    review = make_review()
    labels = make_labels("dismiss")

    dismiss(review, labels, run_id="r1", model="m", seed=None, log_path=log_path)
    dismiss(review, labels, run_id="r1", model="m", seed=None, log_path=log_path)
    escalate_to_product(review, labels, run_id="r1", model="m", seed=None, log_path=log_path)

    lines = log_path.read_text().splitlines()
    assert len(lines) == 3
    for line in lines:
        json.loads(line)  # each line is independently valid JSON


def test_escalate_to_product_never_gated(tmp_path):
    log_path = tmp_path / "log.jsonl"
    review = make_review(body="nothing wrong with the device, just wanted to escalate")
    call = escalate_to_product(review, make_labels("escalate_to_product"), run_id="r1", model="m", seed=None, log_path=log_path)
    assert call.allowed is True
    assert call.gate_reason == ""


def test_create_refund_case_arguments_carry_product_line_and_rationale(tmp_path):
    log_path = tmp_path / "log.jsonl"
    review = make_review(review_id="99", body="it broke after a week")
    labels = Labels(
        defect_signal=True,
        refund_claim=True,
        sentiment="negative",
        product_line="cleanser",
        action="create_refund_case",
        rationale="broke after a week",
    )
    call = create_refund_case(review, labels, run_id="r1", model="m", seed=3, log_path=log_path)
    assert call.arguments["review_id"] == "99"
    assert call.arguments["product_line"] == "cleanser"
    assert call.arguments["rationale"] == "broke after a week"
