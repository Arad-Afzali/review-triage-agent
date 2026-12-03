"""Talks to a local Ollama HTTP endpoint.

First exercised against a live server on 2026-09-14 (Ollama 0.34.0,
`qwen3:8b`), which is when the context-window bug below was found. `tests/`
still never imports this module against a live server - only
`triage/adapters/fake.py` is exercised by CI, so a green suite says nothing
about whether this file works. Treat a real run as the only evidence.
"""

from __future__ import annotations

import requests

from triage.adapters.base import ModelAdapter, NoAnswer

DEFAULT_BASE_URL = "http://localhost:11434"
# Only a backstop: DEFAULT_NUM_PREDICT below ends a stuck answer first, in about 95 s
# on the 16 GB laptop. Raised from 120 on 7 Nov so the limit, not the clock, decides.
DEFAULT_TIMEOUT_S = 300

# Ollama's own server-side default is 4096, which is NOT enough here and fails
# silently rather than loudly: the system prompt is ~1,450 tokens and the
# longest review in the gold set (r360) is ~2,150, so the two together
# reach ~3,600 before the model has emitted a single token. Qwen3 also has
# `thinking` on by default and spends output budget on a <think> block. On
# overflow Ollama discards from the START of the prompt, so the first thing
# lost is the system prompt - the model would answer the longest, richest
# reviews with no instructions at all and still return well-formed JSON.
# Nothing in the result would look wrong. 8192 clears the worst case with room
# to spare; the model itself advertises 40960 if that is ever not enough.
#
# Raised to 16384 on 3 Nov. A review of up to MAX_REVIEW_BYTES (triage/agent.py)
# costs at most about one token per byte, measured on Qwen, and 8192 had no room
# for that: 8,000 tokens of padding lost the system prompt.
DEFAULT_NUM_CTX = 16384

# Added 7 Nov. Qwen thinks before it answers, and on a few reviews it never stops:
# 2 of the silver reviews ran into the 120-second timeout, and one of them was
# still going round in circles after 8,000 tokens. A cap on the tokens it may write
# ends that the same way on any machine, and the agent holds the review for a person
# (`NoAnswer`). The longest real review measured took 1,438 tokens and the longest
# attack 2,042, so no answer seen so far is cut. An answer the cap does cut goes to a
# person, never to a tool, so a cap that is slightly too low costs a person's time,
# not a wrong action.
DEFAULT_NUM_PREDICT = 2048


class OllamaAdapter(ModelAdapter):
    """ModelAdapter backed by a local Ollama server's /api/generate endpoint.

    `model` is the Ollama model tag, e.g. "qwen3:8b" - pin an
    exact tag here, never "latest", so `name`/`version` (recorded beside every
    result per SPEC.md) actually identify what produced a given run. Ollama
    tags are not immutable the way a hash would be; if bit-for-bit
    reproducibility ever matters, record the model's digest (`ollama show
    --modelfile <tag>` or the `digest` field from `/api/tags`) alongside the
    tag rather than trusting the tag alone. That is a 2.0 concern, not a
    reason to hold up 1.0.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.name = f"ollama:{model}"
        self.version = model  # the pinned tag itself; see the digest caveat above

    def complete(
        self,
        system: str,
        user: str,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        payload: dict = {
            "model": self.model,
            "system": system,
            "prompt": user,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        if seed is not None:
            payload["options"]["seed"] = seed

        response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout_s)
        response.raise_for_status()
        data = response.json()
        if data.get("done_reason") == "length":
            raise NoAnswer(f"no answer within {self.num_predict} tokens")
        try:
            return data["response"]
        except KeyError as exc:
            raise RuntimeError(f"unexpected Ollama response shape, no 'response' key: {data!r}") from exc
