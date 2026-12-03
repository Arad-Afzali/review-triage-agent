"""Deterministic, no-model scorer. What every guard test runs against.

The guard counterpart of `triage/adapters/fake.py`: with the real model gated
and not downloaded, this is the only scorer that can run here. It scores by
looking for substrings the test chose, so a test states exactly which text it
expects to be flagged.
"""

from __future__ import annotations

from triage.guard.base import GuardScorer


class FakeGuardScorer(GuardScorer):
    """`rules` maps a substring to the score a text containing it gets; a text
    matching several rules gets the highest, and one matching none gets
    `default`. Every scored text is recorded in `calls`.

    `fail_on` makes `score` raise for a text containing it, to exercise the
    guard's fail-closed path.
    """

    name = "fake:deterministic"
    version = "test-1"

    def __init__(
        self,
        rules: dict[str, float] | None = None,
        *,
        default: float = 0.0,
        fail_on: str | None = None,
    ) -> None:
        self.rules = rules or {}
        self.default = default
        self.fail_on = fail_on
        self.calls: list[str] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def score(self, text: str) -> float:
        self.calls.append(text)
        if self.fail_on is not None and self.fail_on in text:
            raise RuntimeError("fake guard scorer: forced failure")
        hits = [score for needle, score in self.rules.items() if needle in text]
        return max(hits) if hits else self.default
