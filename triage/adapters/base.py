"""The model seam.

One subclass per backend. This is the interface that makes 2.0's Claude
comparison a config change rather than a rewrite, which is the only reason it
exists in 1.0 at all.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class NoAnswer(RuntimeError):
    """The model reached its output limit before it finished an answer.

    On Qwen this means it was still thinking: on a few reviews it never stops, and
    without a limit it runs until the request times out. The agent holds such a
    review for a person instead of counting it as an error.
    """


class ModelAdapter(ABC):
    """Completion-in, text-out. Deliberately narrow.

    Tool calling is implemented above this layer, in the agent, so that a
    backend without native tool calling is still usable and so that the parsing
    path is identical across backends - two backends that parse differently are
    not comparable, and comparability is the point of the 2.0 run.
    """

    name: str = "unset"  # e.g. "ollama:qwen2.5:7b-instruct-q4_K_M"
    version: str = "unset"  # pinned; recorded beside every result

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> str:
        """Return the model's raw text response. Raise on transport failure."""

    def describe(self) -> dict:
        """Identity recorded in every result directory."""
        return {"adapter": type(self).__name__, "name": self.name, "version": self.version}
