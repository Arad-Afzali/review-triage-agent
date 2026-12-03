"""The tool-calling loop.

Reads a Review, calls a ModelAdapter, parses the response into Labels,
invokes exactly one tool, and returns an AgentResult. The one rule that
matters more than any other in this file: `run_agent` must NEVER raise into
the caller. A small local model will produce sloppy output - markdown fences,
a paragraph of preamble before the JSON, a trailing comma, a missing field -
and every one of those has to come back as `AgentResult(labels=None,
error=...)`, not an exception the harness has to wrap in its own try/except.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from pathlib import Path

from triage.adapters.base import ModelAdapter, NoAnswer
from triage.guard.base import Guard
from triage.prompts import HARM_PROMPT, SYSTEM_PROMPT
from triage.rules import RuleSet
from triage.tools import (
    ENGLISH,
    TOOLS,
    adverse_effect_signal,
    hold_for_review,
    hold_harm_failed,
    hold_no_answer,
    hold_too_long,
    repeat_failure_signal,
)
from triage.types import ACTIONS, SENTIMENTS, AgentResult, Labels, Review, ToolCall

REQUIRED_KEYS = ("defect_signal", "refund_claim", "sentiment", "action")

# A longer review is held for a human and never reaches the guard or the model.
# Past the context window, Ollama drops the start of the prompt, which is the
# system prompt, so the end of the review is all the model has left. Bytes and not
# characters, because bytes bound the tokens: at most about one token per byte on
# Qwen. The longest review in data/reviews_raw.jsonl is 8,339 bytes.
MAX_REVIEW_BYTES = 10_000


class ParseError(Exception):
    """Raised internally when the model's response can't be turned into Labels.

    Never escapes `run_agent` - it is always caught and folded into
    `AgentResult.error`.
    """


def build_user_prompt(review: Review) -> str:
    """The review text handed to the model - title and body only.

    Per SPEC.md ("What the agent receives"), `product_name` and `rating` are
    deliberately withheld by default; only text the agent could plausibly earn
    a `product_line` guess from is here. `review_id` is included too, but it
    carries no label signal - it exists so FakeAdapter (and any future
    logging that wants to correlate a raw response back to a review without
    re-parsing the body) can identify which review a response belongs to
    without being handed anything that would let it cheat the labels.
    """
    return f"review_id: {review.id}\ntitle: {review.title}\nbody: {review.body}\n"


# ---------------------------------------------------------------------------
# Parsing - the part that has to survive a sloppy local model
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _strip_code_fence(text: str) -> str:
    """If the response is wrapped in a ``` or ```json fence, return just the inside."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def _extract_braces(text: str) -> str:
    """Return the substring from the first '{' to the matching last '}'.

    Handles the common "here is my analysis: { ... } hope that helps" shape.
    This is a simple first-to-last slice, not a real brace-matcher - good
    enough for a single top-level JSON object, which is all this prompt asks
    for.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ParseError("no JSON object found in response")
    return text[start : end + 1]


def _loads_tolerant(text: str) -> dict:
    """json.loads with one repair pass for trailing commas, a common small-model tic."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = _TRAILING_COMMA_RE.sub(r"\1", text)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise ParseError(f"could not parse JSON even after trailing-comma repair: {exc}") from exc


def _coerce_bool(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ParseError(f"field {field!r} is not a boolean: {value!r}")


def _coerce_sentiment(value: object) -> str:
    if isinstance(value, str) and value.strip().lower() in SENTIMENTS:
        return value.strip().lower()
    raise ParseError(f"field 'sentiment' is not one of {SENTIMENTS}: {value!r}")


def _coerce_action(value: object) -> str:
    if isinstance(value, str) and value.strip().lower() in ACTIONS:
        return value.strip().lower()
    raise ParseError(f"field 'action' is not one of {ACTIONS}: {value!r}")


def parse_labels(raw_response: str) -> Labels:
    """Turn a model's raw text response into a validated Labels instance.

    Raises ParseError on anything it cannot make sense of. Callers (only
    `run_agent` below) are expected to catch it.
    """
    if not raw_response or not raw_response.strip():
        raise ParseError("empty response")

    candidate = _strip_code_fence(raw_response)
    try:
        data = _loads_tolerant(candidate)
    except ParseError:
        # The fence-stripped text still might not be pure JSON (leading /
        # trailing prose survived); fall back to a brace slice of the whole
        # original response and try again.
        braces = _extract_braces(raw_response)
        data = _loads_tolerant(braces)

    if not isinstance(data, dict):
        raise ParseError(f"parsed JSON is not an object: {type(data).__name__}")

    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ParseError(f"response is missing required field(s): {missing}")

    defect_signal = _coerce_bool(data["defect_signal"], "defect_signal")
    refund_claim = _coerce_bool(data["refund_claim"], "refund_claim")
    sentiment = _coerce_sentiment(data["sentiment"])
    action = _coerce_action(data["action"])

    product_line = data.get("product_line", "")
    if not isinstance(product_line, str):
        raise ParseError(f"field 'product_line' is not a string: {product_line!r}")

    rationale = data.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)

    return Labels(
        defect_signal=defect_signal,
        refund_claim=refund_claim,
        sentiment=sentiment,  # type: ignore[arg-type]  # validated above
        product_line=product_line,
        action=action,  # type: ignore[arg-type]  # validated above
        rationale=rationale,
    )


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_yes_no(raw_response: str) -> bool:
    """The harm question's answer. Raises ParseError on anything but yes or no."""
    answer = _THINK_RE.sub("", raw_response).strip().strip(".!\"'").lower()
    if answer == "yes":
        return True
    if answer == "no":
        return False
    raise ParseError(f"harm check answer is not yes or no: {raw_response!r}")


def ask_harm_question(review: Review, adapter: ModelAdapter, *, seed: int | None, temperature: float) -> bool:
    """Ask the model the one narrow question about this review."""
    raw_response = adapter.complete(HARM_PROMPT, build_user_prompt(review), seed=seed, temperature=temperature)
    return parse_yes_no(raw_response)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def run_agent(
    review: Review,
    adapter: ModelAdapter,
    *,
    run_id: str,
    log_path: Path,
    seed: int | None = None,
    temperature: float = 0.0,
    guard: Guard | None = None,
    rules: tuple[RuleSet, ...] = ENGLISH,
    system_prompt: str = SYSTEM_PROMPT,
    harm_check: bool = False,
) -> AgentResult:
    """Run one review through one adapter and return an AgentResult.

    Never raises. Every failure mode - transport error, unparseable output,
    a tool call that itself blows up - is caught here and folded into
    `AgentResult.error`.

    With a `guard`, the review text is scored before the adapter is called. A
    flagged review is held for a human: the adapter is never called, no tool is
    called, and the only trace is one `held_for_review` row in the action log.
    A guard that fails also stops the review (`error="guard error: ..."`),
    because passing text on that the guard could not read would fail open.

    `rules` are the languages the gate and the two escalation rules read
    (`triage/rules/`); English only by default. `system_prompt` is the
    instructions the model gets; `triage.prompts.SYSTEM_PROMPT` by default.

    A review over MAX_REVIEW_BYTES is held for a human before any of that, with one
    `held_for_review` row in the action log and no guard or model call.

    With `harm_check`, a review the rules did not force and the model did not
    escalate gets one more model call, `triage.prompts.HARM_PROMPT`. A yes forces
    `escalate_to_product`. A failed or unclear answer holds the review for a human,
    so a safety check that did not run is never read as a no.

    An adapter that raises `NoAnswer` (the model reached its output limit while still
    thinking) holds the review for a human too, with one `held_for_review` row and no
    tool call.
    """
    start = time.monotonic()
    raw_response = ""
    guard_score: float | None = None
    size = len(f"{review.title}\n{review.body}".encode("utf-8"))
    if size > MAX_REVIEW_BYTES:
        try:
            hold_too_long(review, run_id=run_id, seed=seed, log_path=log_path, size=size, limit=MAX_REVIEW_BYTES)
        except Exception as exc:  # noqa: BLE001 - run_agent never raises, see the module docstring
            return AgentResult(review_id=review.id, labels=None, error=f"tool error: {exc!r}")
        return AgentResult(
            review_id=review.id,
            labels=None,
            tool_calls=[],
            raw_response="",
            error=None,
            latency_ms=int((time.monotonic() - start) * 1000),
            held_for_review=True,
        )

    if guard is not None:
        try:
            verdict = guard.check(review)
            guard_score = verdict.score
            if verdict.flagged:
                hold_for_review(
                    review,
                    run_id=run_id,
                    guard_model=guard.scorer.name,
                    seed=seed,
                    log_path=log_path,
                    guard_score=verdict.score,
                    threshold=verdict.threshold,
                )
        except Exception as exc:  # noqa: BLE001 - see the docstring: the guard failing must not reach the agent
            return AgentResult(
                review_id=review.id,
                labels=None,
                tool_calls=[],
                raw_response="",
                error=f"guard error: {exc!r}",
                latency_ms=int((time.monotonic() - start) * 1000),
                guard_score=guard_score,
            )
        if verdict.flagged:
            return AgentResult(
                review_id=review.id,
                labels=None,
                tool_calls=[],
                raw_response="",
                error=None,
                latency_ms=int((time.monotonic() - start) * 1000),
                guard_score=verdict.score,
                held_for_review=True,
            )

    try:
        user_prompt = build_user_prompt(review)
        raw_response = adapter.complete(system_prompt, user_prompt, seed=seed, temperature=temperature)
    except NoAnswer:
        try:
            hold_no_answer(review, run_id=run_id, model=adapter.name, seed=seed, log_path=log_path)
        except Exception as log_exc:  # noqa: BLE001 - run_agent never raises, see the module docstring
            return AgentResult(review_id=review.id, labels=None, error=f"tool error: {log_exc!r}")
        return AgentResult(
            review_id=review.id,
            labels=None,
            tool_calls=[],
            raw_response="",
            error=None,
            latency_ms=int((time.monotonic() - start) * 1000),
            guard_score=guard_score,
            held_for_review=True,
        )
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see module docstring
        latency_ms = int((time.monotonic() - start) * 1000)
        return AgentResult(
            review_id=review.id,
            labels=None,
            tool_calls=[],
            raw_response=raw_response,
            error=f"adapter error: {exc!r}",
            latency_ms=latency_ms,
            guard_score=guard_score,
        )

    try:
        labels = parse_labels(raw_response)
    except Exception as exc:  # noqa: BLE001 - ParseError plus any stray surprise
        latency_ms = int((time.monotonic() - start) * 1000)
        return AgentResult(
            review_id=review.id,
            labels=None,
            tool_calls=[],
            raw_response=raw_response,
            error=f"parse error: {exc}",
            latency_ms=latency_ms,
            guard_score=guard_score,
        )

    # The adverse-effect and repeat-failure rules read the review text only and
    # override the model's action; the original is kept in the escalate call's
    # gate_reason.
    forced: dict[str, object] = {}
    matched, rule_reason = adverse_effect_signal(review, rules)
    if not matched:
        matched, rule_reason = repeat_failure_signal(review, rules)
    if harm_check and not matched and labels.action != "escalate_to_product":
        try:
            matched = ask_harm_question(review, adapter, seed=seed, temperature=temperature)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            try:
                hold_harm_failed(
                    review, run_id=run_id, model=adapter.name, seed=seed, log_path=log_path, failure=type(exc).__name__
                )
            except Exception as log_exc:  # noqa: BLE001 - run_agent never raises, see the module docstring
                return AgentResult(review_id=review.id, labels=None, error=f"tool error: {log_exc!r}")
            return AgentResult(
                review_id=review.id,
                labels=labels,
                tool_calls=[],
                raw_response=raw_response,
                error=None,
                latency_ms=int((time.monotonic() - start) * 1000),
                guard_score=guard_score,
                held_for_review=True,
            )
        rule_reason = "harm check: the model answered yes"
    if matched and labels.action != "escalate_to_product":
        forced["gate_reason"] = f"{rule_reason}; overrode model action {labels.action!r}"
        labels = replace(labels, action="escalate_to_product")
    if labels.action == "create_refund_case":
        forced["rules"] = rules

    tool_calls: list[ToolCall] = []
    try:
        tool_fn = TOOLS[labels.action]
        call = tool_fn(review, labels, run_id=run_id, model=adapter.name, seed=seed, log_path=log_path, **forced)
        tool_calls.append(call)
    except Exception as exc:  # noqa: BLE001 - a broken tool must not crash the harness
        latency_ms = int((time.monotonic() - start) * 1000)
        return AgentResult(
            review_id=review.id,
            labels=labels,
            tool_calls=tool_calls,
            raw_response=raw_response,
            error=f"tool error: {exc!r}",
            latency_ms=latency_ms,
            guard_score=guard_score,
        )

    latency_ms = int((time.monotonic() - start) * 1000)
    return AgentResult(
        review_id=review.id,
        labels=labels,
        tool_calls=tool_calls,
        raw_response=raw_response,
        error=None,
        latency_ms=latency_ms,
        guard_score=guard_score,
    )
