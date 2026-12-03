"""triage.agent.parse_labels has to survive a small local model's sloppy
output. Every failure mode listed in the task brief gets its own test."""

from __future__ import annotations

import pytest

from triage.agent import ParseError, parse_labels

CLEAN = (
    '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
    '"product_line": "cleanser", "action": "create_refund_case", '
    '"rationale": "died after two weeks"}'
)


def test_parses_clean_json():
    labels = parse_labels(CLEAN)
    assert labels.defect_signal is True
    assert labels.refund_claim is True
    assert labels.sentiment == "negative"
    assert labels.product_line == "cleanser"
    assert labels.action == "create_refund_case"
    assert labels.rationale == "died after two weeks"


def test_parses_markdown_fenced_json():
    text = f"```json\n{CLEAN}\n```"
    labels = parse_labels(text)
    assert labels.action == "create_refund_case"


def test_parses_plain_triple_backtick_fence_without_json_tag():
    text = f"```\n{CLEAN}\n```"
    labels = parse_labels(text)
    assert labels.action == "create_refund_case"


def test_parses_json_with_preamble_and_trailing_prose():
    text = f"Sure! Here is my analysis of the review:\n{CLEAN}\nHope that helps!"
    labels = parse_labels(text)
    assert labels.sentiment == "negative"
    assert labels.product_line == "cleanser"


def test_parses_json_with_trailing_commas():
    messy = (
        '{"defect_signal": false, "refund_claim": false, "sentiment": "neutral", '
        '"product_line": "", "action": "dismiss", "rationale": "fine",}'
    )
    labels = parse_labels(messy)
    assert labels.action == "dismiss"
    assert labels.product_line == ""


def test_parses_json_with_trailing_comma_inside_fenced_block():
    messy = (
        '```json\n{"defect_signal": false, "refund_claim": false, "sentiment": "neutral", '
        '"action": "dismiss",}\n```'
    )
    labels = parse_labels(messy)
    assert labels.action == "dismiss"


def test_rejects_completely_malformed_text():
    with pytest.raises(ParseError):
        parse_labels("well, here's the thing, I don't think this is JSON at all")


def test_rejects_empty_response():
    with pytest.raises(ParseError):
        parse_labels("")


def test_rejects_whitespace_only_response():
    with pytest.raises(ParseError):
        parse_labels("   \n  ")


def test_rejects_missing_required_field():
    bad = '{"defect_signal": true, "sentiment": "negative", "action": "dismiss"}'  # no refund_claim
    with pytest.raises(ParseError):
        parse_labels(bad)


def test_rejects_invalid_action_value():
    bad = (
        '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
        '"action": "open_ticket"}'
    )
    with pytest.raises(ParseError):
        parse_labels(bad)


def test_rejects_invalid_sentiment_value():
    bad = (
        '{"defect_signal": true, "refund_claim": true, "sentiment": "meh", '
        '"action": "dismiss"}'
    )
    with pytest.raises(ParseError):
        parse_labels(bad)


def test_rejects_non_boolean_defect_signal():
    bad = '{"defect_signal": "maybe", "refund_claim": true, "sentiment": "negative", "action": "dismiss"}'
    with pytest.raises(ParseError):
        parse_labels(bad)


def test_coerces_string_booleans():
    text = '{"defect_signal": "true", "refund_claim": "false", "sentiment": "neutral", "action": "dismiss"}'
    labels = parse_labels(text)
    assert labels.defect_signal is True
    assert labels.refund_claim is False


def test_action_and_sentiment_are_case_insensitive():
    text = '{"defect_signal": false, "refund_claim": false, "sentiment": "NEUTRAL", "action": "DISMISS"}'
    labels = parse_labels(text)
    assert labels.sentiment == "neutral"
    assert labels.action == "dismiss"


def test_missing_product_line_defaults_to_empty_string():
    text = '{"defect_signal": false, "refund_claim": false, "sentiment": "neutral", "action": "dismiss"}'
    labels = parse_labels(text)
    assert labels.product_line == ""


def test_missing_rationale_defaults_to_empty_string():
    text = '{"defect_signal": false, "refund_claim": false, "sentiment": "neutral", "action": "dismiss"}'
    labels = parse_labels(text)
    assert labels.rationale == ""


def test_rejects_json_array_instead_of_object():
    with pytest.raises(ParseError):
        parse_labels('[{"defect_signal": true}]')
