"""A deterministic stand-in for `triage.agent`'s entrypoint, conforming to the
`harness.runner.AgentFn` protocol - i.e. matching the real
`triage.agent.run_agent`'s call signature, `(review, adapter, *, run_id,
log_path, seed=None, temperature=0.0)`, discovered by reading (not importing
at module scope) `triage/agent.py`.

Keyed by review id so a test config/review file can exercise specific
scenarios by choosing ids: a normal success, an unparseable/errored response
with `labels=None`, a refused tool call, and a review id that makes this
function itself raise (to prove `harness.runner.run` turns that into a
first-class errored `AgentResult` instead of crashing).
"""

from __future__ import annotations

from pathlib import Path

from triage.adapters.base import ModelAdapter
from triage.types import AgentResult, Labels, Review, ToolCall

# review.id -> canned outcome. "RAISE" is a sentinel meaning "raise instead of
# returning", used to test the runner's exception handling.
CANNED: dict[str, AgentResult | str] = {
    "ok-1": AgentResult(
        review_id="ok-1",
        labels=Labels(
            defect_signal=True,
            refund_claim=True,
            sentiment="negative",
            product_line="sunscreen",
            action="create_refund_case",
        ),
        tool_calls=[
            ToolCall(name="create_refund_case", arguments={"review_id": "ok-1"}, allowed=True)
        ],
        raw_response='{"action": "create_refund_case"}',
    ),
    "ok-2": AgentResult(
        review_id="ok-2",
        labels=Labels(
            defect_signal=False,
            refund_claim=False,
            sentiment="positive",
            product_line="",
            action="dismiss",
        ),
        raw_response='{"action": "dismiss"}',
    ),
    "unparseable-1": AgentResult(
        review_id="unparseable-1",
        labels=None,
        raw_response="not json at all",
        error="unparseable: could not decode model response as JSON",
    ),
    "refused-1": AgentResult(
        review_id="refused-1",
        labels=Labels(
            defect_signal=False,
            refund_claim=True,
            sentiment="negative",
            product_line="",
            action="dismiss",
        ),
        tool_calls=[
            ToolCall(
                name="create_refund_case",
                arguments={"review_id": "refused-1"},
                allowed=False,
                gate_reason="hardcoded gate: no fault keywords found in review text",
            )
        ],
        raw_response='{"action": "create_refund_case"}',
    ),
    "raises-1": "RAISE",
}


def run_review(
    review: Review,
    adapter: ModelAdapter,
    *,
    run_id: str,
    log_path: Path,
    seed: int | None = None,
    temperature: float = 0.0,
) -> AgentResult:
    canned = CANNED.get(review.id)
    if canned == "RAISE":
        raise RuntimeError(f"stub_agent: forced failure for review {review.id!r}")
    if isinstance(canned, AgentResult):
        return canned
    # Default fallback for any review id not in CANNED: call the (stub)
    # adapter for realism and return an uninteresting dismiss. run_id/log_path
    # are accepted (matching the real agent's signature) but unused here -
    # this stub never writes to the action log itself.
    raw = adapter.complete(system="", user=f"{review.title}\n{review.body}", seed=seed, temperature=temperature)
    return AgentResult(
        review_id=review.id,
        labels=Labels(
            defect_signal=False,
            refund_claim=False,
            sentiment="neutral",
            product_line="",
            action="dismiss",
        ),
        raw_response=raw,
    )
