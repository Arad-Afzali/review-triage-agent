"""Run persistence: `results/<run_id>/`, never printed-and-lost.

See SPEC.md, "Run reproducibility": every run directory must record adapter
name + pinned version, seed, temperature, prompt hash, the config used, git
commit if available, UTC timestamp, and the SPEC version. A number whose
inputs cannot be recovered is not a result - this module exists so that
promise is structural, not a habit.

Only depends on `triage.types` (the shared dataclasses), per the project's
lane split - it does not import `triage.agent`, `triage.tools`, or
`triage.prompts`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from triage.types import AgentResult, Labels, ToolCall

# The SPEC.md version this store's schema targets. Bump alongside SPEC.md's
# own changelog if the run-record shape ever needs to change.
SPEC_VERSION = "v1"

META_FILENAME = "meta.json"
RESULTS_FILENAME = "results.jsonl"
ACTION_LOG_FILENAME = "action_log.jsonl"
CONFIG_SNAPSHOT_FILENAME = "config.snapshot.json"


def utcnow_iso() -> str:
    """UTC timestamp, ISO-8601, second precision, explicit 'Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(prefix: str = "run") -> str:
    """A run id: the prefix, the UTC time and 8 random hex characters, so ids sort by time."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{ts}-{uuid.uuid4().hex[:8]}"


def git_commit(cwd: Path | str | None = None) -> str | None:
    """Best-effort current commit hash. None (never an exception) if git is
    unavailable, the directory isn't a repo, or the call fails for any other
    reason - a missing commit hash must not take down a run."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    commit = out.stdout.strip()
    return commit or None


def git_dirty(cwd: Path | str | None = None) -> bool | None:
    """True if tracked files differ from HEAD, so git_commit alone does not
    describe the code that ran. Untracked files are ignored. None on failure,
    same as git_commit."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return bool(out.stdout.strip())


def prompt_hash(system: str, user_template: str) -> str:
    """Stable hash of the exact prompt text used for a run.

    Hashing both strings (rather than just concatenating loosely) keeps a
    system-prompt change and a user-template change from ever colliding to
    the same hash by accident.
    """
    h = hashlib.sha256()
    h.update(system.encode("utf-8"))
    h.update(b"\x00")
    h.update(user_template.encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class RunMeta:
    """Everything SPEC.md's "Run reproducibility" section requires, plus the
    run id and a copy of the config that produced it."""

    run_id: str
    adapter_name: str
    adapter_version: str
    seed: int | None
    temperature: float
    prompt_hash: str
    config: dict[str, Any]
    git_commit: str | None
    created_at_utc: str
    spec_version: str = SPEC_VERSION
    git_dirty: bool | None = None
    # Whether a guard stood in front of the agent, and which one: {enabled,
    # scorer, model, revision, threshold}. None only for a run recorded before
    # the guard existed; a run without one records enabled=false.
    guard: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "RunMeta":
        return RunMeta(
            run_id=d["run_id"],
            adapter_name=d["adapter_name"],
            adapter_version=d["adapter_version"],
            seed=d.get("seed"),
            temperature=d["temperature"],
            prompt_hash=d["prompt_hash"],
            config=d.get("config", {}),
            git_commit=d.get("git_commit"),
            created_at_utc=d["created_at_utc"],
            spec_version=d.get("spec_version", SPEC_VERSION),
            git_dirty=d.get("git_dirty"),
            guard=d.get("guard"),
        )


def agent_result_to_dict(result: AgentResult) -> dict[str, Any]:
    """One AgentResult as a dict, the shape of a results.jsonl line."""
    return {
        "review_id": result.review_id,
        "labels": asdict(result.labels) if result.labels is not None else None,
        "tool_calls": [asdict(tc) for tc in result.tool_calls],
        "raw_response": result.raw_response,
        "error": result.error,
        "latency_ms": result.latency_ms,
        "guard_score": result.guard_score,
        "held_for_review": result.held_for_review,
    }


def agent_result_from_dict(d: dict[str, Any]) -> AgentResult:
    """The reverse of `agent_result_to_dict`."""
    labels_d = d.get("labels")
    labels = Labels(**labels_d) if labels_d is not None else None
    tool_calls = [ToolCall(**tc) for tc in d.get("tool_calls", [])]
    return AgentResult(
        review_id=d["review_id"],
        labels=labels,
        tool_calls=tool_calls,
        raw_response=d.get("raw_response", ""),
        error=d.get("error"),
        latency_ms=d.get("latency_ms", 0),
        guard_score=d.get("guard_score"),
        held_for_review=d.get("held_for_review", False),
    )


class RunStore:
    """Owns one `results/<run_id>/` directory: creation, appending results,
    and reading them back for the scorer."""

    def __init__(self, results_root: Path | str, run_id: str):
        self.run_id = run_id
        self.dir = Path(results_root) / run_id

    # -- writing ----------------------------------------------------------

    def create(self, meta: RunMeta) -> None:
        """Make the run directory and write meta.json. Fails loudly (does not
        silently overwrite) if the run_id already exists - a run_id collision
        silently clobbering an old run's meta.json would be exactly the kind
        of unrecoverable-inputs bug this module exists to prevent."""
        self.dir.mkdir(parents=True, exist_ok=False)
        self._write_json(META_FILENAME, meta.to_dict())

    def copy_config(self, config_path: Path | str) -> None:
        """Snapshot the literal config file bytes alongside the parsed copy
        already embedded in meta.json - belt and braces against a config file
        being edited after the run it produced."""
        config_path = Path(config_path)
        dest = self.dir / f"config.source{config_path.suffix or '.json'}"
        shutil.copyfile(config_path, dest)

    def append_result(self, result: AgentResult) -> None:
        """Add one result to results.jsonl as soon as the review is done."""
        with open(self.dir / RESULTS_FILENAME, "a", encoding="utf-8") as f:
            f.write(json.dumps(agent_result_to_dict(result)) + "\n")

    def write_results(self, results: list[AgentResult]) -> None:
        """Write all results at once, replacing the file."""
        with open(self.dir / RESULTS_FILENAME, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(agent_result_to_dict(result)) + "\n")

    def _write_json(self, name: str, obj: Any) -> None:
        with open(self.dir / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")

    # -- reading ------------------------------------------------------------

    def exists(self) -> bool:
        return self.dir.is_dir()

    def load_meta(self) -> RunMeta:
        """Read meta.json back."""
        path = self.dir / META_FILENAME
        with open(path, encoding="utf-8") as f:
            return RunMeta.from_dict(json.load(f))

    def load_results(self) -> list[AgentResult]:
        """Read results.jsonl back, one AgentResult per line."""
        path = self.dir / RESULTS_FILENAME
        results: list[AgentResult] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                results.append(agent_result_from_dict(json.loads(line)))
        return results


def open_run(results_root: Path | str, run_id: str) -> RunStore:
    """Convenience: open an existing run for reading (scorer/report use)."""
    store = RunStore(results_root, run_id)
    if not store.exists():
        raise FileNotFoundError(f"no such run: {store.dir}")
    return store
