"""Shared test helpers."""

from __future__ import annotations

import csv

import pytest

from paths import GOLD_PATH


def gold_is_labelled() -> bool:
    """True once every row of the gold sheet has its hand labels filled in."""
    with open(GOLD_PATH, encoding="utf-8") as fh:
        return all(row["action"].strip() for row in csv.DictReader(fh))


requires_gold = pytest.mark.skipif(
    not gold_is_labelled(), reason="the gold sheet is not labelled yet"
)
