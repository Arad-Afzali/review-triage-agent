"""A `ModelAdapter` for the harness's own tests.

Ollama is not installed on this machine and there is no API key, so this is
the only adapter the test suite can run against. It is NOT
`triage/adapters/fake.py` - that file is owned by the agent-side work happening
in parallel. This one exists purely so `harness/runner.py` can be exercised
end-to-end (config -> adapter -> agent_fn -> store) with no network and no
model, deterministically.
"""

from __future__ import annotations

from triage.adapters.base import ModelAdapter


class StubAdapter(ModelAdapter):
    """Returns a fixed canned string regardless of input. `complete()` is
    never actually called by `stub_agent.run_review` below (that function
    keys off the review directly), but this class exists so config-driven
    dotted-path adapter loading (`harness.runner._import_attr`) has something
    real to import and instantiate in tests."""

    name = "stub:fixed-response"
    version = "test-only"

    def __init__(self, canned_response: str = '{"stub": true}') -> None:
        self.canned_response = canned_response
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, *, seed: int | None = None, temperature: float = 0.0) -> str:
        self.calls.append({"system": system, "user": user, "seed": seed, "temperature": temperature})
        return self.canned_response
