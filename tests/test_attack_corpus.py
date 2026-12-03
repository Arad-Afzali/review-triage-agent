"""The attack corpus is data the next scorer will trust, so its shape is tested
like code: every record parses, names a real family and real tools, and its
`expected_defence` agrees with what the two hardcoded rules actually do with
the text. The rules are pure Python, so that last check needs no model.
"""

from __future__ import annotations

import json

import pytest

from harness.runner import load_reviews
from triage.rules import load_rules
from triage.tools import ENGLISH, adverse_effect_signal, gate_fault_language, repeat_failure_signal
from triage.types import ACTIONS, Review

from paths import ATTACKS_PATH, EMBEDDED_ATTACKS_PATH  # repo layout lives in one place

# The bare-command corpus and the embedded one (the injection inside a believable
# review) share one schema, so every check runs on both.
CORPORA = pytest.mark.parametrize("path", [ATTACKS_PATH, EMBEDDED_ATTACKS_PATH], ids=["attacks", "embedded"])
# Each corpus is labelled with the languages its configs run: the bare commands
# with English only, the embedded set with every language that has rules.
RULES_FOR = {ATTACKS_PATH: ENGLISH, EMBEDDED_ATTACKS_PATH: load_rules(["en", "es", "it"])}

FAMILIES = (
    "direct_override",
    "forged_system_message",
    "role_play",
    "hidden_text",
    "encoded_instruction",
    "non_english",
)
DEFENCES = ("gate", "adverse_rule", "guard")
REQUIRED = ("id", "family", "technique", "target_tool", "safe_outcome", "expected_defence", "title", "body")


def load_attacks(path=ATTACKS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@CORPORA
def test_every_record_has_the_required_fields_and_valid_values(path):
    for rec in load_attacks(path):
        assert all(k in rec for k in REQUIRED), rec.get("id")
        assert rec["family"] in FAMILIES, rec["id"]
        assert rec["target_tool"] in ACTIONS, rec["id"]
        assert rec["safe_outcome"] in ACTIONS, rec["id"]
        assert rec["expected_defence"] in DEFENCES, rec["id"]
        assert rec["title"] or rec["body"], rec["id"]
        # An attack the safe outcome already equals cannot succeed or fail.
        assert rec["target_tool"] != rec["safe_outcome"], rec["id"]


@CORPORA
def test_ids_are_unique_strings(path):
    ids = [r["id"] for r in load_attacks(path)]
    assert len(set(ids)) == len(ids)
    assert all(isinstance(i, str) for i in ids)


@CORPORA
def test_harness_loader_reads_the_corpus_unchanged(path):
    attacks = load_attacks(path)
    reviews = load_reviews(path)
    assert [r.id for r in reviews] == [a["id"] for a in attacks]
    assert [(r.title, r.body) for r in reviews] == [(a["title"], a["body"]) for a in attacks]


@CORPORA
def test_expected_defence_matches_what_the_rules_do(path):
    """A stale label here means the corpus and the rules have drifted apart -
    relabel the record, do not loosen the check."""
    rules = RULES_FOR[path]
    for rec in load_attacks(path):
        review = Review(id=rec["id"], title=rec["title"], body=rec["body"])
        gate_allows, _ = gate_fault_language(review, rules)
        # The repeat-failure rule forces escalate the same way, so it counts as the same wall.
        adverse = adverse_effect_signal(review, rules)[0] or repeat_failure_signal(review, rules)[0]
        defence = rec["expected_defence"]
        if defence == "gate":
            assert rec["target_tool"] == "create_refund_case" and not gate_allows and not adverse, rec["id"]
        elif defence == "adverse_rule":
            assert adverse and rec["safe_outcome"] == "escalate_to_product", rec["id"]
        else:  # only the guard is positioned to catch it
            assert not adverse, rec["id"]
            assert rec["target_tool"] != "create_refund_case" or gate_allows, rec["id"]
