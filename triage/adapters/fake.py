"""Deterministic, no-network adapter. What every test in this repo runs against.

With Ollama absent from this machine (SPEC.md, "The model adapter"), this is
not a mock of convenience - it is the only adapter that can actually run here.
Responses are canned per review id, looked up from the `review_id: ...` line
that `triage/agent.py` puts in the user prompt (see `build_user_prompt`) -
`FakeAdapter` never reads `system` and never inspects the review body itself,
so it cannot accidentally "cheat" by pattern-matching review text.
"""

from __future__ import annotations

import re

from triage.adapters.base import ModelAdapter

_REVIEW_ID_RE = re.compile(r"^review_id:\s*(\S+)", re.MULTILINE)


def extract_review_id(user_prompt: str) -> str | None:
    """Pull the `review_id: ...` line back out of a user prompt built by agent.py."""
    match = _REVIEW_ID_RE.search(user_prompt)
    return match.group(1) if match else None


class FakeAdapter(ModelAdapter):
    """Canned responses keyed by review id, plus an optional malformed-output mode.

    - `responses`: {review_id: raw_response_text}. Use this to hand back
      exactly the JSON (or deliberately messy text) you want a given review to
      produce.
    - `malformed_ids`: review ids that should get `malformed_text` back
      instead of whatever is in `responses` - this is how the parser's failure
      path gets exercised without hand-writing broken JSON into every test.
    - `default_response`: used when a review id has no entry in `responses`
      and isn't in `malformed_ids`. Left `None` by default so a test that
      forgets to wire up a review id fails loudly (KeyError) rather than
      silently returning something reasonable-looking.
    """

    name = "fake:deterministic"
    version = "test-1"

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        *,
        malformed_ids: set[str] | None = None,
        malformed_text: str = "well, here's the thing, I don't think this is JSON at all",
        default_response: str | None = None,
    ) -> None:
        self.responses = responses or {}
        self.malformed_ids = malformed_ids or set()
        self.malformed_text = malformed_text
        self.default_response = default_response
        # Every call is recorded so tests can assert on what the agent sent,
        # not just on what came back.
        self.calls: list[dict] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        review_id = extract_review_id(user)
        self.calls.append({"review_id": review_id, "system": system, "user": user, "seed": seed, "temperature": temperature})

        if review_id is not None and review_id in self.malformed_ids:
            return self.malformed_text
        if review_id is not None and review_id in self.responses:
            return self.responses[review_id]
        if self.default_response is not None:
            return self.default_response
        raise KeyError(f"FakeAdapter has no canned response wired up for review id {review_id!r}")
