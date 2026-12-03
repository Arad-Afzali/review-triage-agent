"""The defect report groups by product and fault, keeps review text out, and only
counts reviews that have a decision."""

from __future__ import annotations

import json

from harness.defect_patterns import OTHER, fault_types, find_patterns, load_run_labels, render
from triage.rules import load_rules

RULES = load_rules(["en", "es"])
DEFECT = {"defect_signal": True, "action": "create_refund_case"}
FINE = {"defect_signal": False, "action": "dismiss"}


def review(product, body):
    return {"product_name": product, "title": "", "body": body}


def test_every_language_names_the_same_kinds_of_fault():
    english, spanish = RULES
    assert set(english.fault_types) == set(spanish.fault_types)


def test_fault_types_reads_both_languages_and_curly_apostrophes():
    assert fault_types("It won’t turn on", RULES) == ["stopped working"]
    assert fault_types("La batería no dura", RULES) == ["battery or charging"]
    assert fault_types("The colour is odd", RULES) == [OTHER]


def test_fault_types_leaves_out_the_phrases_that_only_look_like_faults():
    assert fault_types("It takes away the dead skin", RULES) == [OTHER]
    assert fault_types("Setting it up was a pain in the rear", RULES) == [OTHER]
    assert fault_types("I put on a water based serum first", RULES) == [OTHER]


def test_two_reviews_of_one_product_make_a_pattern_and_one_does_not():
    reviews = {
        "1": review("moisturising cream", "It smelled rancid"),
        "2": review("Moisturising  Cream", "Rancid from the first day"),
        "3": review("sunscreen", "It smelled rancid"),
        "4": review("moisturising cream", "Love it"),
    }
    labels = {"1": DEFECT, "2": DEFECT, "3": DEFECT, "4": FINE}
    patterns = find_patterns(labels, reviews, RULES)
    spoiled = [p for p in patterns if p.fault == "spoiled or expired"]
    assert [(p.product, p.review_ids, p.product_reviews) for p in spoiled] == [("moisturising cream", ("1", "2"), 3)]


def test_a_forced_escalation_counts_even_when_the_model_saw_no_defect():
    reviews = {"1": review("sunscreen", "It gave me a rash"), "2": review("sunscreen", "A rash on my cheek")}
    labels = {i: {"defect_signal": False, "action": "escalate_to_product"} for i in reviews}
    assert find_patterns(labels, reviews, RULES)[0].fault == "harm to the user"


def test_an_id_with_no_review_is_left_out():
    assert find_patterns({"x": DEFECT}, {}, RULES) == []


def test_the_report_holds_ids_and_never_the_review_text():
    reviews = {str(i): review("moisturising cream", f"Broken, write to secret{i}@example.com") for i in range(2)}
    text = render(find_patterns({i: DEFECT for i in reviews}, reviews, RULES), "t", 2)
    assert "`0`, `1`" in text
    assert "secret" not in text


def test_an_errored_or_held_row_has_no_decision_yet(tmp_path):
    rows = [
        {"review_id": "good", "labels": DEFECT, "error": None, "held_for_review": False},
        {"review_id": "stuck", "labels": DEFECT, "error": "harm check error", "held_for_review": False},
        {"review_id": "held", "labels": DEFECT, "error": None, "held_for_review": True},
        {"review_id": "unread", "labels": None, "error": "parse error", "held_for_review": False},
    ]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert set(load_run_labels(tmp_path)) == {"good"}
