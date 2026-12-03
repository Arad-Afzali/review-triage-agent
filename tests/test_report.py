"""harness/report.py: the non-negotiable reporting rules, checked as text
assertions against the rendered markdown - not just "it renders".
"""

from __future__ import annotations

import json
import re

from harness.report import render_markdown
from harness.scorer import score_run
from harness.store import RunMeta

from tests.test_scorer import GOLD, RESULTS, SILVER_SOURCES

META = RunMeta(
    run_id="test-run",
    adapter_name="stub:fixed-response",
    adapter_version="test-only",
    seed=7,
    temperature=0.0,
    prompt_hash="deadbeef",
    config={"include_metadata": False},
    git_commit="abc123",
    created_at_utc="2026-09-13T00:00:00Z",
)

from tests.conftest import requires_gold


def render():
    score = score_run(RESULTS, GOLD, SILVER_SOURCES, run_id="test-run")
    return render_markdown(score, META)


def test_report_never_states_a_single_overall_accuracy_figure():
    text = render()
    # No line of the form "accuracy: NN%" or "Overall accuracy" etc. Support
    # counts must always ride alongside a rate - this is the closest thing to
    # a mechanical check of SPEC.md's "never a single overall accuracy figure"
    # rule that doesn't require re-implementing a markdown parser.
    assert not re.search(r"overall\s+accuracy", text, re.IGNORECASE)
    # There must be no bare top-level "N% correct" without a support count on
    # the same line for sentiment / product_line, which are the two fields
    # scored as plain accuracy.
    for line in text.splitlines():
        if "%" in line and "correct" in line.lower():
            assert re.search(r"\d+\s*/\s*\d+", line), f"rate without support: {line!r}"


def test_report_includes_per_class_support_for_action():
    text = render()
    assert "`create_refund_case`" in text
    assert "`escalate_to_product`" in text
    assert "`dismiss`" in text
    assert "Support (gold)" in text


def test_report_includes_the_sample_artefact_caveat():
    text = render()
    assert "20%" in text
    assert "5%" in text
    assert "enriched" in text.lower()


def test_report_includes_product_line_twice():
    text = render()
    assert text.count("product_line") >= 2
    assert "text" in text  # the product_line_source == "text" subset callout
    assert "honest number" in text.lower()


def test_report_includes_outcomes_as_first_class_not_dropped():
    text = render()
    assert "refused" in text.lower()
    assert "unparseable" in text.lower()
    assert "missing" in text.lower()


def test_report_includes_run_reproducibility_fields():
    text = render()
    for field in ["run_id", "adapter", "seed", "temperature", "prompt hash", "git commit", "SPEC version"]:
        assert field.lower() in text.lower(), f"missing reproducibility field: {field}"


def test_escalate_split_counts_each_reason_from_the_run(tmp_path):
    from harness.report import _render_escalate_split, escalate_split

    reasons = tmp_path / "reasons.csv"
    reasons.write_text("id,reason\n1,safety_or_repeat\n2,safety_or_repeat\n3,product_feedback\n")
    rows = [
        {"review_id": "1", "labels": {"action": "escalate_to_product"}},
        {"review_id": "2", "labels": {"action": "dismiss"}},
        {"review_id": "3", "labels": None},  # held or errored: not escalated
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    split = escalate_split(tmp_path, reasons)

    assert split == {"safety_or_repeat": (2, 1), "product_feedback": (1, 0)}
    assert "| `safety_or_repeat` | 2 | 1 | 1 / 2 (50.0%) |" in _render_escalate_split(split)


@requires_gold
def test_the_real_reason_file_tags_every_gold_escalate_row_and_nothing_else():
    import csv

    from harness.scorer import load_gold
    from paths import GOLD_ESCALATE_REASONS_PATH, GOLD_PATH

    tagged = {r["id"]: r["reason"] for r in csv.DictReader(open(GOLD_ESCALATE_REASONS_PATH))}
    escalate = {g.id for g in load_gold(GOLD_PATH) if g.action == "escalate_to_product"}
    assert set(tagged) == escalate
    assert set(tagged.values()) <= {"safety_or_repeat", "product_feedback"}

