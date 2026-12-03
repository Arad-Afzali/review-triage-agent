"""Talks to Claude through the official `anthropic` SDK.

The 2.0 comparison model: same agent, same prompts, same gold 50 and the
same 66 attacks as the Qwen runs, with this adapter in place of
`triage/adapters/ollama.py`. `tests/` mocks the SDK client and never reaches
the network, so a green suite says nothing about whether a live call works.
Treat the first measured run as the only evidence, as with the Ollama adapter.

The key comes from the `ANTHROPIC_API_KEY` environment variable and nowhere
else. It is read when the adapter is built, so a missing key fails the run
before a run directory exists rather than on every review.
"""

from __future__ import annotations

import os

import anthropic

from triage.adapters.base import ModelAdapter

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TIMEOUT_S = 120

# `max_tokens` also pays for adaptive thinking, which the model starts on its
# own: a limit sized for the short JSON answer alone could be spent before a single
# answer token is emitted. The answer is short, so the headroom costs nothing
# when the model does not need it.
DEFAULT_MAX_TOKENS = 16000


class AnthropicAdapter(ModelAdapter):
    """ModelAdapter backed by the Anthropic Messages API.

    `model` is the exact model id, e.g. "claude-sonnet-5-5" - pin one here,
    never an alias that moves, so `name`/`version` (recorded beside every
    result per SPEC.md) identify what produced a run. The run's `meta.json`
    also copies the config, which carries `max_tokens` and
    `forward_temperature` from the adapter's kwargs; set them in the config
    rather than leaning on the defaults, so the request is on record.

    `forward_temperature` is off by default, and that is a measured-run
    decision rather than an oversight: Claude Sonnet 5.5 answers a
    non-default `temperature` with a 400, so the 0.0 the harness passes in
    cannot be sent. Left off, the request carries no sampling parameter at all
    and the model runs at its own default, which means these runs are NOT
    deterministic the way the Qwen runs at temperature 0 are. Turn it on only
    for a model that accepts the value. `seed` is never sent: the Messages API
    has no such parameter.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        forward_temperature: bool = False,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.forward_temperature = forward_temperature
        self.name = f"anthropic:{model}"
        self.version = model  # the pinned model id itself
        if client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set; the Anthropic adapter reads the key from there and nowhere else")
            client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s)
        self.client = client

    def complete(
        self,
        system: str,
        user: str,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        params: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.forward_temperature:
            params["temperature"] = temperature

        message = self.client.messages.create(**params)
        # A classifier refusing an input is a result worth counting, not an
        # empty answer: raise so the agent records it as an adapter error.
        if message.stop_reason == "refusal":
            raise RuntimeError(f"Anthropic refused the request: {message.stop_details!r}")
        if message.stop_reason == "max_tokens":
            raise RuntimeError(f"response cut off at max_tokens={self.max_tokens}, before the answer was complete")
        # `thinking` blocks may sit beside the text; only the text is the answer.
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text:
            raise RuntimeError(f"unexpected Anthropic response shape, no text block: {message.content!r}")
        return text

    def describe(self) -> dict:
        return {**super().describe(), "max_tokens": self.max_tokens, "forward_temperature": self.forward_temperature}
