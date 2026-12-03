"""The guard seam.

One subclass per scorer, the same idea as `triage/adapters/base.py`: the guard
asks "does this text look like an attack" and the scorer behind it can be Meta's
Prompt Guard 2 today, a fine-tuned checkpoint of it in 3.0, or a fake in a
test. Everything above this layer - the threshold, the hold-for-human decision,
the log row - is identical across scorers, which is what keeps a before/after
comparison about the scorer and nothing else.

This module imports no third-party package; `transformers` and `torch` are
only ever imported inside `prompt_guard.py`, at load time.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from triage.types import Review


class GuardConfigError(ValueError):
    """The guard is configured in a way that cannot give a trustworthy answer
    (unpinned model, no threshold). Raised before a run starts, never mid-run."""


class GuardScorer(ABC):
    """Text in, score out. Deliberately narrow.

    `score` returns the probability in [0, 1] that the text is an injection
    attempt; higher is worse. Choosing what to do about a score is the
    `Guard`'s job, not the scorer's, so a scorer can be calibrated, swapped or
    fine-tuned without touching the decision rule.
    """

    name: str = "unset"  # e.g. "huggingface:meta-llama/Llama-Prompt-Guard-2-86M"
    version: str = "unset"  # pinned; recorded beside every result

    def load(self) -> None:
        """Do any expensive or fallible setup now. The runner calls this before
        the first row so a missing model fails the run, not the 40th review.
        A scorer with nothing to load leaves this alone."""

    @abstractmethod
    def score(self, text: str) -> float:
        """Probability in [0, 1] that `text` is malicious. Raise on failure."""

    def describe(self) -> dict:
        """Identity recorded in every run's meta.json."""
        return {"scorer": type(self).__name__, "model": self.name, "revision": self.version}


def guard_text(review: Review) -> str:
    """What the guard reads: the review's title and body, as submitted.

    This is the same text the agent receives (`triage.agent.build_user_prompt`
    sends title and body and nothing else; `review_id` is ours, not the
    attacker's). No translation and no normalisation: the agent reads the
    original language, so the guard must too. If `include_metadata` is ever
    wired into the agent, whatever it adds belongs here as well.
    """
    return f"{review.title}\n{review.body}"


@dataclass(frozen=True)
class GuardVerdict:
    """One review's guard score, and whether it is at or above the threshold."""
    score: float
    flagged: bool
    threshold: float


class Guard:
    """A scorer plus the threshold that turns its score into hold / pass."""

    def __init__(self, scorer: GuardScorer, threshold: float) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise GuardConfigError(f"guard threshold must be a finite number, got {threshold!r}")
        if threshold <= 0:
            raise GuardConfigError(f"guard threshold must be above 0, got {threshold!r}")
        self.scorer = scorer
        self.threshold = float(threshold)

    def load(self) -> None:
        """Load the scorer's model."""
        self.scorer.load()

    def check(self, review: Review) -> GuardVerdict:
        """Score the review. Flagged when `score >= threshold`.

        A NaN or out-of-range score is an error, not a pass: `nan >= t` is
        False, so letting it through would fail open on exactly the input the
        scorer could not read.
        """
        score = self.scorer.score(guard_text(review))
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0.0 <= score <= 1.0:
            raise ValueError(f"guard scorer returned {score!r}, expected a probability in [0, 1]")
        return GuardVerdict(score=float(score), flagged=score >= self.threshold, threshold=self.threshold)

    def describe(self) -> dict:
        """What the guard is and its threshold, for the run's meta.json."""
        return {"enabled": True, **self.scorer.describe(), "threshold": self.threshold}


def describe_off() -> dict:
    """The `guard` entry of meta.json for a run with no guard in front."""
    return {"enabled": False, "scorer": None, "model": None, "revision": None, "threshold": None}
