"""Config-driven run harness: config in, `results/<run_id>/` out.

Deliberately does NOT import `triage.agent`, `triage.tools`, or
`triage.prompts` at module import time. Those are owned by another agent
working in parallel and may be mid-write. This module's only hard dependency
on `triage/` is `triage.types` (the shared dataclasses) and
`triage.adapters.base` (the `ModelAdapter` ABC) - both explicitly "already
written" per SPEC.md and safe to import.

The actual agent implementation and model adapter are named in the config and
imported lazily, by dotted path, at `run()` call time - so:

  - `import harness.runner` never fails because `triage/agent.py` is broken or
    half-written.
  - swapping backends (2.0's Claude adapter) is a config edit, not a code
    change - the point SPEC.md makes about the adapter seam, extended to the
    agent seam too.
  - a config can inject a stub agent/adapter directly (see tests/), so the
    harness is fully testable with no model and no network.

This harness makes one assumption SPEC.md does not pin down: the call
signature of the agent entrypoint. It is declared once, here, as `AgentFn`,
matched (by reading, not importing, `triage/agent.py`'s `run_agent`) to
`(review, adapter, *, run_id, log_path, seed=None, temperature=0.0) ->
AgentResult`. If that signature ever changes, a run against the real agent
fails loudly with a wrapped TypeError on every row (see the try/except in
`run()`) rather than silently miscounting - visible immediately in the
outcomes table, not a subtle wrong number.

Known gap, stated plainly rather than silently worked around: SPEC.md's
`include_metadata` config flag has no effect on `triage.agent.run_agent` as
written - `build_user_prompt` always sends title+body only, with no toggle for
adding `product_name`/`rating`. The flag is still accepted, validated, and
recorded in every run's `meta.json` (so a future run that flips it is
distinguishable from one that doesn't), but it is not passed to `agent_fn`
because the current agent has no parameter to receive it. Wiring it through is
`triage/agent.py`'s work, not this harness's.
"""

from __future__ import annotations

import csv
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Protocol

from triage.adapters.base import ModelAdapter
from triage.guard.base import Guard, GuardConfigError, GuardScorer, describe_off
from triage.rules import load_rules
from triage.types import AgentResult, Review

from . import store


class AgentFn(Protocol):
    """The contract this harness assumes for `triage.agent`'s entrypoint.

    Not part of SPEC.md's interface contract (only types.py and
    adapters/base.py are pinned there) - this is the harness's own declared
    assumption about the function named in config["agent"]["entrypoint"].
    Must return an AgentResult and should not raise for an ordinary model
    failure (that belongs in AgentResult.error) - but if it does raise, the
    runner catches it and records an errored AgentResult rather than losing
    the row or crashing the run.
    """

    def __call__(
        self,
        review: Review,
        adapter: ModelAdapter,
        *,
        run_id: str,
        log_path: Path,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> AgentResult: ...

    # When the run has a guard the runner also passes `guard=<Guard>`, which
    # `triage.agent.run_agent` accepts. Without a guard the keyword is not
    # passed at all, so an agent that predates it is called exactly as before.


def _import_attr(dotted: str) -> Any:
    """'package.module:attr' -> the attr, imported at call time.

    Not at module import time - this is what keeps `harness.runner` importable
    even while `triage/agent.py` is mid-write; only a `run()` that actually
    names the broken module fails, and it fails with a clear ImportError
    rather than corrupting a result.
    """
    module_name, sep, attr_name = dotted.partition(":")
    if not sep or not attr_name:
        raise ValueError(f"expected 'module.path:attr', got {dotted!r}")
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attr_name)
    except AttributeError as e:
        raise AttributeError(f"{module_name!r} has no attribute {attr_name!r}") from e


def load_config(path: str | Path) -> dict[str, Any]:
    """JSON only. SPEC.md allows YAML or JSON for configs/; this harness picks
    JSON to stay stdlib-only (PyYAML is not a stdlib module and pulling it in
    for config parsing alone isn't justified)."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_scorer(guard_config: dict[str, Any]) -> GuardScorer:
    """The scorer named by a config's `guard` block, not yet loaded.

    Shared with `harness.guard_calibration`, so the threshold is calibrated on
    the same scorer, with the same pin, that the run will use.
    """
    entrypoint = guard_config.get("entrypoint", "triage.guard.prompt_guard:PromptGuard2Scorer")
    return _import_attr(entrypoint)(**guard_config.get("kwargs", {}))


def build_guard(config: dict[str, Any]) -> Guard | None:
    """The guard a config asks for (not yet loaded), or None when it asks for none.

    The `guard` block is optional and `enabled` is the switch, so a before/after
    pair of configs differs in that one value. An enabled guard with no
    threshold or no pinned model raises here, before a run directory exists.
    """
    guard_config = config.get("guard")
    if not guard_config or not guard_config.get("enabled", False):
        return None
    threshold = guard_config.get("threshold")
    if threshold is None:
        raise GuardConfigError(
            "guard.threshold is not set. Calibrate it on the silver reviews "
            "(python -m harness.guard_calibration <config>) and write the result into the config."
        )
    return Guard(build_scorer(guard_config), threshold)


def _accepts_param(agent_fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(agent_fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _accepts_guard(agent_fn: Any) -> bool:
    return _accepts_param(agent_fn, "guard")


def _resolve_text(config: dict[str, Any], key: str, base_dir: Path) -> str:
    """Resolve the text a config names - hashed for reproducibility, and for the
    system prompt also the text sent to the model - in order:

    1. `{key}_entrypoint` - a dotted path, imported lazily (same as
       `_import_attr`, and for the same reason: no module-level coupling to
       `triage/`). If it resolves to a string (e.g. `triage.prompts:SYSTEM_PROMPT`),
       that string is used directly - the hash then always matches whatever
       the real agent actually sends, with no risk of a config's copy-pasted
       prompt text drifting out of sync with the source of truth. If it
       resolves to a callable (e.g. `triage.agent:build_user_prompt`, which
       builds the user turn per-review rather than from a static template),
       its source is hashed instead via `inspect.getsource` - a proxy for "the
       template used" when there is no single template string.
    2. `{key}_path` - a file path, relative to the config file.
    3. `{key}` - an inline string in the config itself.

    Falls back to `""` if none are present.
    """
    entrypoint_key = f"{key}_entrypoint"
    if entrypoint_key in config:
        obj = _import_attr(config[entrypoint_key])
        if isinstance(obj, str):
            return obj
        if callable(obj):
            try:
                return inspect.getsource(obj)
            except (OSError, TypeError):
                return repr(obj)
        return str(obj)

    path_key = f"{key}_path"
    if path_key in config:
        p = Path(config[path_key])
        if not p.is_absolute():
            p = base_dir / p
        return p.read_text(encoding="utf-8")

    return str(config.get(key, ""))


def load_reviews(path: str | Path) -> list[Review]:
    """Reviews as the agent sees them: `id`, `title`, `body`, plus the
    metadata fields the agent is NOT given by default (SPEC.md, "What the
    agent receives"). Accepts JSONL (one review object per line, matching
    reviews_raw.jsonl's shape) or CSV (matching gold_candidates.csv's shape,
    for running the harness directly against the labelled subset)."""
    path = Path(path)
    reviews: list[Review] = []
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                reviews.append(_review_from_row(row))
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                reviews.append(_review_from_row(json.loads(line)))
    return reviews


def _review_from_row(row: dict[str, Any]) -> Review:
    rating = row.get("rating")
    return Review(
        id=str(row["id"]),
        title=row.get("title") or "",
        body=row.get("body") or "",
        product_name=row.get("product_name") or None,
        rating=int(rating) if rating not in (None, "") else None,
    )


def run(
    config: dict[str, Any],
    *,
    config_path: Path | str | None = None,
    results_root: Path | str | None = None,
    run_id: str | None = None,
    agent_fn: AgentFn | None = None,
    adapter: ModelAdapter | None = None,
    guard: Guard | None = None,
) -> Path:
    """Execute one run per `config` and persist it through `store.py`.

    `agent_fn` and `adapter` can be injected directly - every test does this
    with a stub, and it's how a caller who already has objects in hand (rather
    than dotted-path strings) uses this function. When omitted they are loaded
    from `config["agent"]["entrypoint"]` / `config["adapter"]["entrypoint"]`.
    `guard` works the same way: injected, or built from `config["guard"]`.

    Returns the run directory path.
    """
    base_dir = Path(config_path).parent if config_path else Path(".")

    reviews_path = Path(config["reviews_path"])
    if not reviews_path.is_absolute():
        reviews_path = base_dir / reviews_path
    reviews = load_reviews(reviews_path)

    if adapter is None:
        adapter_cfg = config["adapter"]
        adapter_cls = _import_attr(adapter_cfg["entrypoint"])
        adapter = adapter_cls(**adapter_cfg.get("kwargs", {}))

    if agent_fn is None:
        agent_cfg = config.get("agent", {})
        # "triage.agent:run_agent" matches the real signature discovered by
        # reading triage/agent.py - see the module docstring.
        entrypoint = agent_cfg.get("entrypoint", "triage.agent:run_agent")
        agent_fn = _import_attr(entrypoint)

    if guard is None:
        guard = build_guard(config)
    if guard is not None:
        if not _accepts_guard(agent_fn):
            raise ValueError("the config enables the guard, but the agent entrypoint takes no `guard` argument")
        guard.load()  # a missing model fails the run now, before a run directory exists

    # Which languages the gate and the escalation rules read (triage/rules/).
    # Left out, the agent's own default applies: English only.
    agent_kwargs: dict[str, Any] = {"guard": guard} if guard is not None else {}
    if "languages" in config:
        if not _accepts_param(agent_fn, "rules"):
            raise ValueError("the config sets languages, but the agent entrypoint takes no `rules` argument")
        agent_kwargs["rules"] = load_rules(config["languages"])  # an unknown code fails here, before a run directory
    if config.get("harm_check", False):
        if not _accepts_param(agent_fn, "harm_check"):
            raise ValueError("the config sets harm_check, but the agent entrypoint takes no `harm_check` argument")
        agent_kwargs["harm_check"] = True

    seed = config.get("seed")
    temperature = float(config.get("temperature", 0.0))
    include_metadata = bool(config.get("include_metadata", False))
    if include_metadata:
        # Recorded in meta.json regardless (so the request is never lost),
        # but see the module docstring: today's triage.agent.run_agent has no
        # parameter to receive this, so it is silently a no-op unless someone
        # is warned - don't let a run look like the metadata comparison ran
        # when it didn't.
        import warnings

        warnings.warn(
            "config sets include_metadata=true, but triage.agent.run_agent "
            "(as currently written) has no way to receive it - this run will "
            "still be text-only. Recorded in meta.json for provenance either way.",
            stacklevel=2,
        )

    system_prompt = _resolve_text(config, "system_prompt", base_dir)
    user_prompt_template = _resolve_text(config, "user_prompt_template", base_dir)
    # The system prompt a config names is the one sent, not only the one hashed.
    # Every config before this named triage.prompts:SYSTEM_PROMPT, the agent's
    # own default, so their runs are unchanged. The user turn is the review
    # itself (triage.agent.build_user_prompt) and is not swapped.
    if system_prompt and _accepts_param(agent_fn, "system_prompt"):
        agent_kwargs["system_prompt"] = system_prompt

    if results_root is None:
        results_root = Path(config.get("results_root", "results"))
        if not results_root.is_absolute():
            results_root = base_dir / results_root
    else:
        results_root = Path(results_root)
    run_id = run_id or store.new_run_id(config.get("run_prefix", "run"))

    meta = store.RunMeta(
        run_id=run_id,
        adapter_name=getattr(adapter, "name", "unset"),
        adapter_version=getattr(adapter, "version", "unset"),
        seed=seed,
        temperature=temperature,
        prompt_hash=store.prompt_hash(system_prompt, user_prompt_template),
        config=config,
        git_commit=store.git_commit(base_dir),
        created_at_utc=store.utcnow_iso(),
        spec_version=config.get("spec_version", store.SPEC_VERSION),
        git_dirty=store.git_dirty(base_dir),
        guard=guard.describe() if guard is not None else describe_off(),
    )

    run_store = store.RunStore(results_root, run_id)
    run_store.create(meta)
    if config_path is not None:
        run_store.copy_config(config_path)

    # `triage/tools.py`'s action log is per-run evidence (SPEC.md: "the log is
    # the evidence") - scope it inside this run's own directory so it's found
    # and archived alongside everything else in `RunStore.dir`, never off in
    # some shared/ambiguous location.
    log_path = run_store.dir / config.get("action_log_filename", store.ACTION_LOG_FILENAME)

    for review in reviews:
        try:
            result = agent_fn(
                review,
                adapter,
                run_id=run_id,
                log_path=log_path,
                seed=seed,
                temperature=temperature,
                **agent_kwargs,
            )
        except Exception as exc:
            # triage/agent.py is owned by another agent and may fail in ways
            # this harness can't predict. A crash there must become a
            # first-class errored result, never a lost row or a crashed run -
            # see SPEC.md, "Count and report errors ... as first-class
            # outcomes, not as dropped rows."
            result = AgentResult(
                review_id=review.id,
                labels=None,
                tool_calls=[],
                raw_response="",
                error=f"agent_fn raised {type(exc).__name__}: {exc}",
            )
        run_store.append_result(result)

    return run_store.dir


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the triage agent over a config.")
    parser.add_argument("config", type=str, help="path to a configs/*.json file")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--results-root", type=str, default=None)
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = load_config(config_path)
    run_dir = run(
        config,
        config_path=config_path,
        results_root=args.results_root,
        run_id=args.run_id,
    )
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
