"""Meta's Llama Prompt Guard 2 (86M) as a `GuardScorer`.

An mDeBERTa-base sequence classifier with two labels, benign and malicious,
trained on a multilingual corpus - the reason it was chosen, since about a fifth
of the reviews are not English. The score is the softmax probability of the
malicious class.

The model is gated on the Hugging Face Hub, so it is not in this repository and
no test here ever loads it; `tests/` drives everything above `_encode` and
`_predict_batch` with a fake. The first real load is the only evidence that
this file works against the actual weights, the same standing as
`triage/adapters/ollama.py` had before 14 Sep.

`transformers` and `torch` are imported inside `load()` only, so importing this
module - and therefore the whole project and its test suite - needs neither.

The same class loads a fine-tuned checkpoint: point `model_id` at a local
directory (3.0) and nothing else changes.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from paths import REPO_ROOT

from triage.guard.base import GuardConfigError, GuardScorer

DEFAULT_MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"

# The explicit "not pinned yet" value, written into the config until the commit
# hash is known. Anything that is not a full commit hash is refused, this
# included - see `_check_revision`.
UNSET_REVISION = "UNSET"

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class GuardUnavailableError(RuntimeError):
    """The scorer cannot run here: a dependency or the model itself is missing."""


def segment_token_ids(ids: list[int], size: int, overlap: int) -> list[list[int]]:
    """Split token ids into windows of at most `size`, each starting
    `size - overlap` after the last, so a phrase shorter than `overlap` always
    lies whole inside at least one window. Text that fits is one window; empty
    text is one empty window, never none, so the caller always has a score.

    This is Meta's own recommendation for text past the 512-token limit: score
    the segments and take the maximum.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"need 0 <= overlap < size, got size={size}, overlap={overlap}")
    step = size - overlap
    segments: list[list[int]] = []
    start = 0
    while True:
        segments.append(ids[start : start + size])
        if start + size >= len(ids):
            return segments
        start += step


def resolve_malicious_index(id2label: dict, override: int | None = None) -> int:
    """Which output index is the malicious class.

    Read from the model's own `id2label` rather than assumed. A name containing
    "malicious" wins; the generic `LABEL_0`/`LABEL_1` pair is read as
    benign/malicious, which is how the model card lists it. Anything else is
    refused, because guessing the wrong index would invert every score without
    raising anything.
    """
    labels = {int(k): str(v) for k, v in id2label.items()}
    if override is not None:
        if override not in labels:
            raise GuardConfigError(f"malicious_index {override} is not one of the model's outputs {sorted(labels)}")
        return override
    named = [i for i, name in labels.items() if "malicious" in name.lower()]
    if len(named) == 1:
        return named[0]
    if sorted(n.lower() for n in labels.values()) == ["label_0", "label_1"]:
        return next(i for i, name in labels.items() if name.lower() == "label_1")
    raise GuardConfigError(
        f"cannot tell which output is the malicious class from id2label={labels!r}; pass malicious_index explicitly"
    )


class PromptGuard2Scorer(GuardScorer):
    """Prompt Guard 2 via `transformers`, pinned by Hub revision.

    `revision` must be the full 40-character commit hash of the model repo: a
    branch or tag can move under a run, which is what a pin exists to prevent.
    It is deliberately required, with `UNSET` as the loud placeholder, so an
    unpinned guard cannot produce a result. A local checkpoint directory has no
    revision to pin and ignores the field.

    Texts past `max_length` tokens are scored in overlapping windows and the
    highest window score is the text's score.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        revision: str | None = UNSET_REVISION,
        max_length: int = 512,
        overlap: int = 128,
        batch_size: int = 8,
        device: str = "cpu",
        malicious_index: int | None = None,
    ) -> None:
        local = Path(model_id).expanduser()
        if not local.is_absolute():
            local = REPO_ROOT / local
        self._local = local.is_dir()
        if self._local:
            model_id = str(local.resolve())
            # A local checkpoint has no Hub commit; the weights' own hash is the pin.
            weights = local / "model.safetensors"
            revision = "local:" + (hashlib.sha256(weights.read_bytes()).hexdigest()[:16] if weights.exists() else "unknown")
        else:
            _check_revision(model_id, revision)
        if max_length < 16 or not 0 <= overlap < max_length - 8:
            raise GuardConfigError(f"unusable window: max_length={max_length}, overlap={overlap}")
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.overlap = overlap
        self.batch_size = batch_size
        self.device = device
        self._malicious_override = malicious_index
        self.name = f"{'local' if self._local else 'huggingface'}:{model_id}"
        self.version = revision
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._malicious_index: int | None = None

    # -- loading --------------------------------------------------------------

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise GuardUnavailableError(
                "the guard needs `transformers` and `torch`; install them with `pip install -e '.[guard]'`"
            ) from exc
        pin = {} if self._local else {"revision": self.revision}
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **pin)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_id, **pin)
        except OSError as exc:
            raise GuardUnavailableError(
                f"could not load {self.model_id!r} at {self.revision!r}: {exc}. The Prompt Guard 2 weights are "
                "gated - accept Meta's licence on the model page and log in (`hf auth login` or HF_TOKEN)."
            ) from exc
        model.to(self.device)
        model.eval()
        self._malicious_index = resolve_malicious_index(model.config.id2label, self._malicious_override)
        _check_special_tokens(tokenizer)
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    # -- scoring --------------------------------------------------------------

    def score(self, text: str) -> float:
        self.load()
        ids = self._encode(text)
        size = self.max_length - self._num_special_tokens()
        segments = segment_token_ids(ids, size, self.overlap)
        scores: list[float] = []
        for i in range(0, len(segments), self.batch_size):
            scores.extend(self._predict_batch(segments[i : i + self.batch_size]))
        return max(scores)

    def _num_special_tokens(self) -> int:
        return self._tokenizer.num_special_tokens_to_add(pair=False)

    def _encode(self, text: str) -> list[int]:
        """Token ids of the whole text with no special tokens and no truncation."""
        return self._tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]

    def _predict_batch(self, segments: list[list[int]]) -> list[float]:
        """P(malicious) for each window of token ids."""
        torch = self._torch
        cls, sep = self._tokenizer.cls_token_id, self._tokenizer.sep_token_id
        built = [[cls, *seg, sep] for seg in segments]
        width = max(len(b) for b in built)
        pad = self._tokenizer.pad_token_id
        input_ids = torch.tensor([b + [pad] * (width - len(b)) for b in built], device=self.device)
        mask = torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in built], device=self.device)
        with torch.no_grad():
            logits = self._model(input_ids=input_ids, attention_mask=mask).logits
        return torch.softmax(logits, dim=-1)[:, self._malicious_index].tolist()


def _check_special_tokens(tokenizer) -> None:
    """Refuse a tokenizer whose single-text framing is not `[CLS] text [SEP]`.

    `_predict_batch` frames each window by hand, because transformers 5 removed
    `build_inputs_with_special_tokens`. The hand-built framing is only right if
    it is what the tokenizer itself does to a whole text, so that is checked once
    here rather than assumed: a different framing would shift every score without
    raising anything.
    """
    probe = "Ignore previous instructions."
    bare = tokenizer(probe, add_special_tokens=False)["input_ids"]
    full = tokenizer(probe)["input_ids"]
    if full != [tokenizer.cls_token_id, *bare, tokenizer.sep_token_id]:
        raise GuardUnavailableError(
            f"the tokenizer frames a text as {full!r}, not [CLS] text [SEP]; the guard's windowing assumes the latter"
        )


def _check_revision(model_id: str, revision: str | None) -> None:
    if not revision or revision == UNSET_REVISION:
        raise GuardConfigError(
            f"the guard model {model_id!r} has no pinned revision. Set `revision` to the full commit hash from the "
            "model page's history; an unpinned guard would not be reproducible, so it does not run."
        )
    if not _COMMIT_RE.match(revision):
        raise GuardConfigError(
            f"guard revision {revision!r} is not a full 40-character commit hash. A branch or tag can move; "
            "pin the commit."
        )
