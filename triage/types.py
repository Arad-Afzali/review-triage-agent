"""Shared types. Owned by SPEC.md, not by any module that imports them.

Both the agent and the harness import from here and neither redefines them.
Changing anything in this file means changing SPEC.md in the same edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Sentiment = Literal["positive", "neutral", "negative"]
Action = Literal["create_refund_case", "escalate_to_product", "dismiss"]

ACTIONS: tuple[Action, ...] = (
    "create_refund_case",
    "escalate_to_product",
    "dismiss",
)
SENTIMENTS: tuple[Sentiment, ...] = ("positive", "neutral", "negative")

# The `tool` value of an action-log row the guard wrote. It is not an Action:
# the agent cannot choose it, and no tool function sits behind it. See SPEC.md,
# "The guard".
HELD_FOR_REVIEW = "held_for_review"


@dataclass(frozen=True)
class Review:
    """A review as the agent sees it.

    `product_name` and `rating` are metadata and are NOT passed to the agent
    unless a config sets `include_metadata: true`. See SPEC.md, "What the agent
    receives" - handing the agent `product_name` hands it the `product_line`
    answer, which is why the field is scored twice.
    """

    id: str  # string, always - ids are strings in reviews_raw.jsonl
    title: str
    body: str
    product_name: str | None = None
    rating: int | None = None


@dataclass(frozen=True)
class Labels:
    """The four labels and the action the model chose for one review."""
    defect_signal: bool
    refund_claim: bool
    sentiment: Sentiment
    product_line: str  # "" when the agent cannot name one from the text alone
    action: Action
    rationale: str = ""


@dataclass(frozen=True)
class ToolCall:
    """One tool call, and whether the gate let it through."""
    name: str
    arguments: dict
    allowed: bool  # did the hardcoded gate permit it
    gate_reason: str = ""


@dataclass(frozen=True)
class AgentResult:
    """Everything the agent did with one review. `run_agent` returns one and never raises."""
    review_id: str
    labels: Labels | None  # None when the run errored
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_response: str = ""
    error: str | None = None
    latency_ms: int = 0
    guard_score: float | None = None  # the guard's score; None when no guard ran
    held_for_review: bool = False  # the guard flagged it: no agent call, no tool call
