"""Hand-worked arithmetic fixtures for harness/scorer.py.

SPEC.md: "The scorer MUST be tested against known inputs; a wrong scorer
silently invalidates every number the project reports." Every expected number
below is computed by hand in the comments, not by re-running the code under
test - the whole point is to catch the scorer computing something that merely
looks plausible.
"""

from __future__ import annotations

import math

import pytest

from triage.types import AgentResult, Labels, ToolCall

from harness.scorer import (
    GoldRow,
    confusion_matrix,
    per_class_metrics,
    score_run,
    text_source_gold_ids,
)


def approx(x, y, tol=1e-9):
    if x is None or y is None:
        return x is y
    return math.isclose(x, y, abs_tol=tol)


# ---------------------------------------------------------------------------
# Fixture: 6 hand-picked gold rows + 6 hand-picked predictions.
#
# Gold:
#   g1 CWC   defect=T refund=T sent=negative line=sunscreen       source=text
#   g2 CWC   defect=T refund=T sent=negative line=cleanser      source=text
#   g3 ETP   defect=T refund=F sent=negative line=serum      source=metadata
#   g4 ETP   defect=F refund=F sent=neutral  line=moisturising cream      source=text
#   g5 dism  defect=T refund=F sent=positive line=eye cream      source=metadata
#   g6 dism  defect=F refund=F sent=positive line=moisturising cream source=metadata
#
# Predictions:
#   p1 -> CWC,  defect=T, refund=T, sent=negative, line=sunscreen       (all correct)
#   p2 -> ETP,  defect=T, refund=F, sent=negative, line=cleanser      (action+refund wrong)
#   p3 -> dism, defect=T, refund=F, sent=neutral,  line=serum      (action+sentiment wrong)
#   p4 -> ETP,  defect=T, refund=F, sent=neutral,  line=Moisturising  Cream (defect+line wrong)
#   p5 -> ERRORED: labels=None, error mentions "unparseable"
#   p6 -> dism, defect=F, refund=F, sent=positive, line=""        (line wrong, rest correct)
# ---------------------------------------------------------------------------

GOLD = [
    GoldRow("g1", "sunscreen", 1, "t", "b", True, True, "negative", "sunscreen", "create_refund_case"),
    GoldRow("g2", "cleanser", 1, "t", "b", True, True, "negative", "cleanser", "create_refund_case"),
    GoldRow("g3", "serum", 2, "t", "b", True, False, "negative", "serum", "escalate_to_product"),
    GoldRow("g4", "moisturising cream", 2, "t", "b", False, False, "neutral", "moisturising cream", "escalate_to_product"),
    GoldRow("g5", "eye cream", 5, "t", "b", True, False, "positive", "eye cream", "dismiss"),
    GoldRow("g6", "moisturising cream", 5, "t", "b", False, False, "positive", "moisturising cream", "dismiss"),
]

SILVER_SOURCES = {
    "g1": "text",
    "g2": "text",
    "g3": "metadata",
    "g4": "text",
    "g5": "metadata",
    "g6": "metadata",
}

RESULTS = {
    "g1": AgentResult(
        review_id="g1",
        labels=Labels(True, True, "negative", "sunscreen", "create_refund_case"),
        tool_calls=[ToolCall("create_refund_case", {}, allowed=True)],
    ),
    "g2": AgentResult(
        review_id="g2",
        labels=Labels(True, False, "negative", "cleanser", "escalate_to_product"),
        tool_calls=[
            ToolCall("create_refund_case", {}, allowed=False, gate_reason="no fault keywords")
        ],
    ),
    "g3": AgentResult(
        review_id="g3",
        labels=Labels(True, False, "neutral", "serum", "dismiss"),
    ),
    "g4": AgentResult(
        review_id="g4",
        labels=Labels(True, False, "neutral", "Moisturising  Cream", "escalate_to_product"),
        tool_calls=[ToolCall("escalate_to_product", {}, allowed=True)],
    ),
    "g5": AgentResult(
        review_id="g5",
        labels=None,
        raw_response="not json",
        error="unparseable: could not decode model response as JSON",
    ),
    "g6": AgentResult(
        review_id="g6",
        labels=Labels(False, False, "positive", "", "dismiss"),
    ),
}


def test_per_class_metrics_action_hand_worked():
    gold = [g.action for g in GOLD]
    pred = [RESULTS[g.id].labels.action if RESULTS[g.id].labels else None for g in GOLD]
    metrics = {m.label: m for m in per_class_metrics(gold, pred, ["create_refund_case", "escalate_to_product", "dismiss"])}

    cwc = metrics["create_refund_case"]
    assert cwc.support == 2
    assert cwc.predicted == 1
    assert cwc.tp == 1
    assert approx(cwc.precision, 1.0)
    assert approx(cwc.recall, 0.5)

    etp = metrics["escalate_to_product"]
    assert etp.support == 2
    assert etp.predicted == 2
    assert etp.tp == 1
    assert approx(etp.precision, 0.5)
    assert approx(etp.recall, 0.5)

    dismiss = metrics["dismiss"]
    assert dismiss.support == 2
    assert dismiss.predicted == 2
    assert dismiss.tp == 1
    assert approx(dismiss.precision, 0.5)
    assert approx(dismiss.recall, 0.5)


def test_confusion_matrix_action_hand_worked():
    gold = [g.action for g in GOLD]
    pred = [RESULTS[g.id].labels.action if RESULTS[g.id].labels else None for g in GOLD]
    labels = ["create_refund_case", "escalate_to_product", "dismiss"]
    m = confusion_matrix(gold, pred, labels)

    assert m["create_refund_case"] == {"create_refund_case": 1, "escalate_to_product": 1, "dismiss": 0, "ERROR": 0}
    assert m["escalate_to_product"] == {"create_refund_case": 0, "escalate_to_product": 1, "dismiss": 1, "ERROR": 0}
    assert m["dismiss"] == {"create_refund_case": 0, "escalate_to_product": 0, "dismiss": 1, "ERROR": 1}


def test_per_class_metrics_boolean_hand_worked():
    gold = [str(g.defect_signal).lower() for g in GOLD]
    pred = [str(RESULTS[g.id].labels.defect_signal).lower() if RESULTS[g.id].labels else None for g in GOLD]
    metrics = {m.label: m for m in per_class_metrics(gold, pred, ["true", "false"])}

    true_m = metrics["true"]
    assert true_m.support == 4  # g1,g2,g3,g5
    assert true_m.predicted == 4  # p1,p2,p3,p4
    assert true_m.tp == 3  # g1,g2,g3 (g5 is None)
    assert approx(true_m.precision, 0.75)
    assert approx(true_m.recall, 0.75)

    false_m = metrics["false"]
    assert false_m.support == 2  # g4,g6
    assert false_m.predicted == 1  # p6 only
    assert false_m.tp == 1  # g6
    assert approx(false_m.precision, 1.0)
    assert approx(false_m.recall, 0.5)


def test_text_source_gold_ids_selects_the_honest_subset():
    ids = text_source_gold_ids({g.id for g in GOLD}, SILVER_SOURCES)
    assert ids == {"g1", "g2", "g4"}


def test_text_source_gold_ids_raises_on_incomplete_join():
    """This is the guard against a silent int/str id-type mismatch: if the
    silver map is missing (or mistyped) even one gold id, the join must raise
    loudly rather than silently score a smaller-than-expected subset."""
    incomplete = dict(SILVER_SOURCES)
    del incomplete["g4"]
    with pytest.raises(AssertionError):
        text_source_gold_ids({g.id for g in GOLD}, incomplete)


def test_text_source_gold_ids_raises_on_int_keyed_map():
    """Simulates the exact catastrophic failure mode SPEC.md warns about:
    ids compared as int vs str. If the silver source map were ever built with
    int keys while gold ids are (correctly) strings, every lookup misses and
    the join silently collapses to nothing - this must raise, not return an
    empty/partial set."""
    int_keyed = {int(g.id[1:]): src for g, src in zip(GOLD, SILVER_SOURCES.values())}
    with pytest.raises(AssertionError):
        text_source_gold_ids({g.id for g in GOLD}, int_keyed)


def test_score_run_end_to_end_hand_worked():
    score = score_run(RESULTS, GOLD, SILVER_SOURCES, run_id="test-run")

    assert score.n_gold == 6

    action_by_label = {m.label: m for m in score.action_per_class}
    assert action_by_label["create_refund_case"].recall == pytest.approx(0.5)
    assert action_by_label["escalate_to_product"].precision == pytest.approx(0.5)
    assert action_by_label["dismiss"].support == 2

    defect_by_label = {m.label: m for m in score.defect_signal_per_class}
    assert defect_by_label["true"].tp == 3
    assert defect_by_label["false"].recall == pytest.approx(0.5)

    refund_by_label = {m.label: m for m in score.refund_claim_per_class}
    # gold: T,T,F,F,F,F  pred: T,F,F,F,None,F
    assert refund_by_label["true"].support == 2
    assert refund_by_label["true"].tp == 1
    assert refund_by_label["true"].recall == pytest.approx(0.5)
    assert refund_by_label["false"].support == 4
    assert refund_by_label["false"].tp == 3
    assert refund_by_label["false"].precision == pytest.approx(0.75)

    # sentiment: correct on g1,g2,g4,g6 = 4/6
    assert score.sentiment_correct == 4
    assert score.sentiment_support == 6
    assert score.sentiment_accuracy == pytest.approx(4 / 6)

    # product_line is compared after product_family() lower-cases it and
    # collapses spaces, since gold and the agent use the same device-type list.
    #
    # over all 6: correct on g1,g2,g3,g4 = 4/6
    #   g4 is the case worth reading: gold "moisturising cream", predicted
    #   "Moisturising  Cream". Case and spacing are not a wrong answer.
    #   g5 (predicted None) and g6 (predicted "") stay wrong: saying nothing about
    #   a review that does name its device is a miss, and that distinction is why
    #   product_family preserves None and "" instead of collapsing them.
    assert score.product_line_all.correct == 4
    assert score.product_line_all.total == 6

    # over the text-only subset {g1,g2,g4}: all three correct = 3/3
    assert score.product_line_text_only.correct == 3
    assert score.product_line_text_only.total == 3
    assert score.product_line_text_only_ids == 3

    o = score.outcomes
    assert o.n_gold == 6
    assert o.n_found == 6
    assert o.n_missing == 0
    assert o.n_errored == 1
    assert o.n_unparseable == 1  # backward-compatible alias for n_parse_errors
    assert o.n_parse_errors == 1  # g5's error string mentions "unparseable"/"json"
    assert o.n_adapter_errors == 0
    assert o.n_tool_errors == 0
    assert o.n_other_errors == 0
    assert o.n_scorable_labels == 5
    assert o.n_tool_calls == 3
    assert o.n_tool_calls_refused == 1
    assert o.n_rows_with_refusal == 1


def test_error_classification_matches_real_agent_prefixes():
    """triage/agent.py's run_agent prefixes its three failure modes exactly
    this way - see harness/scorer.py's _classify_error docstring."""
    from harness.scorer import _classify_error

    assert _classify_error("adapter error: ConnectionError('refused')") == "adapter"
    assert _classify_error("parse error: no JSON object found in response") == "parse"
    assert _classify_error("tool error: KeyError('boom')") == "tool"
    assert _classify_error("something unexpected happened") == "other"
    # Case-insensitive substring fallback still catches parse-shaped errors
    # that don't use the exact triage.agent prefix (e.g. a hand-built stub).
    assert _classify_error("Could not decode the model's JSON output") == "parse"


def test_score_run_handles_missing_rows_without_dropping_them():
    """A gold id with NO row at all in the run (agent crashed hard enough
    that nothing was ever written) must show up as missing/errored, not
    silently shrink the denominator."""
    partial_results = dict(RESULTS)
    del partial_results["g3"]

    score = score_run(partial_results, GOLD, SILVER_SOURCES, run_id="partial-run")
    assert score.n_gold == 6
    assert score.outcomes.n_missing == 1
    assert score.outcomes.n_found == 5
    assert score.outcomes.n_errored == 2  # g3 (missing) + g5 (explicit error)
    assert "g3" in score.outcomes.missing_ids

    # g3's action (escalate_to_product) must still count as an unrecovered
    # miss for that class, not vanish from support: gold support stays 2
    # (g3, g4), but g3 now contributes a miss instead of its old TP, leaving
    # only g4's TP.
    etp = {m.label: m for m in score.action_per_class}["escalate_to_product"]
    assert etp.support == 2
    assert etp.tp == 1  # g4 only; g3 is missing so it can't match
