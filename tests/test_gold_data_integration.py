"""Sanity checks against the real ground-truth files (not synthetic
fixtures): `data/gold_candidates.csv` and `data/labels_silver.jsonl`.

These don't test scoring arithmetic (that's tests/test_scorer.py, against
hand-worked synthetic fixtures) - they test that the scorer's *loaders* agree
with what SPEC.md says about the real data, so a
path or parsing mistake here is caught before it ever reaches a real run.
"""

from __future__ import annotations

import csv

from harness.scorer import load_gold, load_silver_product_line_sources, text_source_gold_ids

from paths import GOLD_PATH, SILVER_PATH  # repo layout lives in one place

from tests.conftest import requires_gold


def _gold_ids() -> list[str]:
    with open(GOLD_PATH, encoding="utf-8") as fh:
        return [row["id"] for row in csv.DictReader(fh)]


def test_gold_candidates_has_exactly_50_unique_string_ids():
    ids = _gold_ids()
    assert len(ids) == 50
    assert len(set(ids)) == 50
    assert all(isinstance(i, str) and i.startswith("r") for i in ids)


@requires_gold
def test_gold_loads_with_every_label_filled():
    rows = load_gold(GOLD_PATH)
    assert len(rows) == 50
    assert {r.action for r in rows} <= {"create_refund_case", "escalate_to_product", "dismiss"}


def test_join_against_labels_silver_is_a_complete_1to1_match():
    """The join this project's reporting rule depends on: every gold id must
    resolve to a product_line_source in the silver file, on string ids. The
    helper raises AssertionError itself if the join is incomplete."""
    gold_ids = set(_gold_ids())
    sources = load_silver_product_line_sources(SILVER_PATH)
    text_ids = text_source_gold_ids(gold_ids, sources)
    assert text_ids == {i for i in gold_ids if sources[i] == "text"}
