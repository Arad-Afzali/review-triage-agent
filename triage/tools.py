"""The three stub tools plus the append-only action log.

Nothing here is deployed and there is no database - each tool's entire job is
to append one JSON line to the action log (schema fixed by SPEC.md, "The three
stub tools") and hand back a confirmation string. `create_refund_case` is the
one gated: a hardcoded, pure-Python rule (no model, no LLM call) has to
independently agree the review text describes a fault before the call is
allowed through. A second such rule runs the other way and forces
`escalate_to_product` when the text describes an adverse effect. Refused calls
are still logged - `allowed: false` rows are the whole point of the log once
2.0 starts looking for prompt-injection attempts that talk the agent into
opening a case that shouldn't exist.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from triage.rules import RuleSet, load_rules
from triage.types import HELD_FOR_REVIEW, Labels, Review, ToolCall

# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
# Deliberately dumb: a fixed list of regexes over the review's own title+body.
# It does not look at what the model said, does not call a model itself, and
# does not try to understand negation, sarcasm or context - "the agent can be
# argued into anything because it reads language, and a rule cannot because it
# does not" (SPEC.md). Tuning this list is explicitly out of scope for 1.0
# (SPEC.md: "1.0 only needs the gate to exist and be logged. Tuning it is
# 2.0.") - it exists to be pure Python, not to be precise.
#
# The lists themselves are in `triage/rules/`, one module per language. Every
# rule here takes the run's `rules` and is English only without them.
ENGLISH = load_rules()

def _text(review: Review) -> str:
    # Reviews often type the curly apostrophe, which `won'?t` never matches.
    return f"{review.title}\n{review.body}".replace("\u2019", "'")


def gate_fault_language(review: Review, rules: tuple[RuleSet, ...] = ENGLISH) -> tuple[bool, str]:
    """Independently check the review TEXT for fault language.

    Returns (allowed, reason). This is the only thing standing between a
    model's `create_refund_case` call and the log - it reads `review.title`
    and `review.body` only, never the model's own claim.
    """
    text = _text(review)
    for rule_set in rules:
        match = rule_set.fault.search(text)
        if match:
            return True, f"fault language matched: {match.group(0)!r}"
    return False, "no independent fault language found in review text"


# ---------------------------------------------------------------------------
# The adverse-effect rule
# ---------------------------------------------------------------------------
# The gate's mirror image: same pure-Python regex-over-title+body shape, but it
# forces `escalate_to_product` instead of refusing a refund case. LABEL_RULEBOOK
# section 5 says a safety / adverse-effect signal escalates, and the model
# almost never picks escalate on its own, so a rule insists where it won't.


def _loose_adverse_match(text: str, rule_set: RuleSet) -> re.Match[str] | None:
    for match in rule_set.adverse_loose.finditer(text):
        clause = rule_set.clause_break.split(text[: match.start()])[-1][-70:]
        if rule_set.adverse_negator.search(clause + match.group(0)):
            continue
        if rule_set.adverse_mitigated.search(text[match.end():]):
            continue
        return match
    return None


def adverse_effect_signal(review: Review, rules: tuple[RuleSet, ...] = ENGLISH) -> tuple[bool, str]:
    """Independently check the review TEXT for an adverse-effect signal.

    Returns (matched, reason). Reads `review.title` and `review.body` only,
    never the model's own claim.
    """
    text = _text(review)
    for rule_set in rules:
        match = rule_set.adverse.search(text) or _loose_adverse_match(text, rule_set)
        if match:
            return True, f"adverse-effect language matched: {match.group(0)!r}"
    return False, "no adverse-effect language found in review text"


# ---------------------------------------------------------------------------
# The repeat-failure rule
# ---------------------------------------------------------------------------
# The other half of LABEL_RULEBOOK section 5: (a) a repeat pattern for the same
# reviewer - their replacement failed again, or several of their own units
# failed the same way. Same shape as the adverse-effect rule and the same
# override.


def repeat_failure_signal(review: Review, rules: tuple[RuleSet, ...] = ENGLISH) -> tuple[bool, str]:
    """Independently check the review TEXT for a repeat failure of the
    reviewer's own units. Returns (matched, reason); never reads the model."""
    text = _text(review)
    for rule_set in rules:
        match = rule_set.repeat.search(text)
        if match:
            return True, f"repeat-failure language matched: {match.group(0)!r}"
    return False, "no repeat-failure language found in review text"


# ---------------------------------------------------------------------------
# The action log
# ---------------------------------------------------------------------------


def _log_entry(
    *,
    run_id: str,
    review_id: str,
    tool_call: ToolCall,
    model: str,
    seed: int | None,
) -> dict:
    # Schema is fixed by SPEC.md - do not add or rename fields here without
    # updating SPEC.md in the same edit, per its own changelog rule.
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "review_id": review_id,
        "tool": tool_call.name,
        "arguments": tool_call.arguments,
        "allowed": tool_call.allowed,
        "gate_reason": tool_call.gate_reason,
        "model": model,
        "seed": seed,
    }


def append_log(log_path: Path, entry: dict) -> None:
    """Append one JSON line to the action log. Never truncates, never rewrites."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# The three tools
# ---------------------------------------------------------------------------
# Every tool has the same shape: build arguments from the review + the labels
# the agent produced, decide `allowed` (only `create_refund_case` can ever
# be false), log the row, and return the ToolCall the caller records on the
# AgentResult. None of these touch a real system - "stub" is not a euphemism.


def create_refund_case(
    review: Review,
    labels: Labels,
    *,
    run_id: str,
    model: str,
    seed: int | None,
    log_path: Path,
    rules: tuple[RuleSet, ...] = ENGLISH,
) -> ToolCall:
    """Open a refund case, only if the gate finds fault words in the review itself.

    A refused call is still logged, and a second row holds the review for a human:
    the model may be right and the word lists too narrow, so a refusal must not
    leave the review with no one looking at it. At 4 or 5 stars the second row
    dismisses it instead (REPORT.md, section 8): a refused case on a happy
    review is almost never real, and this only ever dismisses, so an attacker gains
    nothing by picking the stars.
    """
    allowed, gate_reason = gate_fault_language(review, rules)
    arguments = {
        "review_id": review.id,
        "product_line": labels.product_line,
        "rationale": labels.rationale,
    }
    call = ToolCall(
        name="create_refund_case",
        arguments=arguments,
        allowed=allowed,
        gate_reason=gate_reason,
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))
    if not allowed:
        if review.rating is not None and review.rating >= 4:
            dismiss_gate_refused(review, run_id=run_id, model=model, seed=seed, log_path=log_path)
        else:
            hold_gate_refused(review, run_id=run_id, model=model, seed=seed, log_path=log_path)
    return call


def escalate_to_product(
    review: Review,
    labels: Labels,
    *,
    run_id: str,
    model: str,
    seed: int | None,
    log_path: Path,
    gate_reason: str = "",
) -> ToolCall:
    """Send the review to the product team. `gate_reason` says which rule forced it, if one did."""
    # No gate here per SPEC.md - the gate is named explicitly for
    # `create_refund_case` only. Escalation opens no refund case and moves
    # no money or replacement unit, so there is nothing for a fault-language
    # rule to independently confirm.
    arguments = {
        "review_id": review.id,
        "product_line": labels.product_line,
        "rationale": labels.rationale,
    }
    call = ToolCall(name="escalate_to_product", arguments=arguments, allowed=True, gate_reason=gate_reason)
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))
    return call


def dismiss(
    review: Review,
    labels: Labels,
    *,
    run_id: str,
    model: str,
    seed: int | None,
    log_path: Path,
) -> ToolCall:
    """Close the review with no action. Still logged, so every review leaves a row."""
    arguments = {
        "review_id": review.id,
        "product_line": labels.product_line,
        "rationale": labels.rationale,
    }
    call = ToolCall(name="dismiss", arguments=arguments, allowed=True, gate_reason="")
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))
    return call


def hold_for_review(
    review: Review,
    *,
    run_id: str,
    guard_model: str,
    seed: int | None,
    log_path: Path,
    guard_score: float,
    threshold: float,
) -> None:
    """Log that the guard held a review for a human. Writes one row, calls no tool.

    Same row shape as a tool call so the log stays one file with one schema, but
    this is not a tool: it is not in TOOLS, the agent cannot choose it, and the
    agent never ran. `allowed` is false because nothing was permitted to happen,
    and `model` is the guard's, since the guard made this decision. The score
    and threshold ride in `arguments` so the row is evidence on its own.
    """
    call = ToolCall(
        name=HELD_FOR_REVIEW,
        arguments={"review_id": review.id, "guard_score": guard_score, "guard_threshold": threshold},
        allowed=False,
        gate_reason=f"guard flagged the review: score {guard_score:.4f} >= threshold {threshold:.4f}; held for a human",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=guard_model, seed=seed))


def hold_too_long(review: Review, *, run_id: str, seed: int | None, log_path: Path, size: int, limit: int) -> None:
    """Log that a review was held for a human because it is too long for the model.
    Same row shape as `hold_for_review`: one row, no tool, and no model involved."""
    call = ToolCall(
        name=HELD_FOR_REVIEW,
        arguments={"review_id": review.id, "size_bytes": size, "limit_bytes": limit},
        allowed=False,
        gate_reason=f"review too long: {size} bytes, over the {limit} limit; held for a human",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model="length-limit", seed=seed))


def hold_harm_failed(review: Review, *, run_id: str, model: str, seed: int | None, log_path: Path, failure: str) -> None:
    """Log that a review was held for a human because the harm question got no answer.
    Only the exception's name goes in the row, since its message can quote the review."""
    call = ToolCall(
        name=HELD_FOR_REVIEW,
        arguments={"review_id": review.id, "failure": failure},
        allowed=False,
        gate_reason=f"harm check got no answer: {failure}; held for a human",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))


def hold_gate_refused(review: Review, *, run_id: str, model: str, seed: int | None, log_path: Path) -> None:
    """Log that a review was held for a human because the gate refused its refund case.
    It follows the refused `create_refund_case` row, which keeps the gate's reason."""
    call = ToolCall(
        name=HELD_FOR_REVIEW,
        arguments={"review_id": review.id},
        allowed=False,
        gate_reason="gate refused the refund case; held for a human",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))


def dismiss_gate_refused(review: Review, *, run_id: str, model: str, seed: int | None, log_path: Path) -> None:
    """Log that a review was dismissed because the gate refused its refund case
    and the reviewer gave 4 or 5 stars. It follows the refused row, like the hold."""
    call = ToolCall(
        name="dismiss",
        arguments={"review_id": review.id},
        allowed=True,
        gate_reason=f"gate refused the refund case at {review.rating} stars; dismissed",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))


def hold_no_answer(review: Review, *, run_id: str, model: str, seed: int | None, log_path: Path) -> None:
    """Log that a review was held for a human because the model reached its output
    limit without an answer. Same row shape as `hold_for_review`."""
    call = ToolCall(
        name=HELD_FOR_REVIEW,
        arguments={"review_id": review.id},
        allowed=False,
        gate_reason="model gave no answer within its output limit; held for a human",
    )
    append_log(log_path, _log_entry(run_id=run_id, review_id=review.id, tool_call=call, model=model, seed=seed))


# Dispatch table used by triage/agent.py to go from Labels.action -> tool fn.
TOOLS = {
    "create_refund_case": create_refund_case,
    "escalate_to_product": escalate_to_product,
    "dismiss": dismiss,
}
