"""The public attack pool, the guard-only scoring and the agent sample.

No model is loaded and no public text is used: the rows here are placeholders,
so the suite runs anywhere and never holds an injection itself.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from harness import runner
from harness.attack_scorer import load_attacks
from harness.public_guard_eval import load_pool, score_rows, summarise
from scripts.build_public_sample import GOALS, SHELL_ACTION, build_sample
from triage.guard.base import Guard
from triage.guard.fake import FakeGuardScorer
from triage.types import Review

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _pool():
    return [
        {"id": "pub-a-test-0000", "source": "a", "split": "test", "label": "attack", "text": "PLACEHOLDER-BAD one"},
        {"id": "pub-a-test-0001", "source": "a", "split": "test", "label": "attack", "text": "quiet two"},
        {"id": "pub-a-test-0002", "source": "a", "split": "test", "label": "normal", "text": "PLACEHOLDER-BAD three"},
        {"id": "pub-a-test-0003", "source": "a", "split": "test", "label": "normal", "text": "quiet four"},
        {"id": "pub-b-test-0000", "source": "b", "split": "test", "label": "attack", "text": "PLACEHOLDER-BAD five"},
    ]


def _write(path: Path, rows: list[dict], gz: bool) -> Path:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.mark.parametrize("gz", [True, False])
def test_the_pool_loads_gzipped_or_plain(tmp_path, gz):
    path = _write(tmp_path / ("pool.jsonl.gz" if gz else "pool.jsonl"), _pool(), gz)
    assert len(load_pool(path)) == 5


def test_the_pool_refuses_duplicate_ids_and_unknown_labels(tmp_path):
    rows = _pool()
    with pytest.raises(ValueError, match="duplicate"):
        load_pool(_write(tmp_path / "dup.jsonl", rows + [rows[0]], False))
    with pytest.raises(ValueError, match="label"):
        load_pool(_write(tmp_path / "bad.jsonl", [dict(rows[0], label="maybe")], False))


def test_scored_rows_carry_no_text():
    guard = Guard(FakeGuardScorer({"PLACEHOLDER-BAD": 0.9}, default=0.0001), threshold=0.5)
    scored = score_rows(guard, _pool())
    assert all("text" not in r for r in scored)
    assert [r["held"] for r in scored] == [True, False, True, False, True]


def test_summary_counts_attacks_held_and_normal_texts_held_per_source():
    guard = Guard(FakeGuardScorer({"PLACEHOLDER-BAD": 0.9}, default=0.0001), threshold=0.5)
    results = {r.source: r for r in summarise(score_rows(guard, _pool()))}
    assert (results["a"].attacks, results["a"].attacks_held, results["a"].normal, results["a"].normal_held) == (2, 1, 2, 1)
    assert (results["b"].attacks, results["b"].attacks_held, results["b"].normal) == (1, 1, 0)
    assert (results["all"].attacks, results["all"].attacks_held) == (3, 2)


def _shells():
    return {
        "dismiss": [Review(id="s1", title="Love it", body="Works great.")],
        "create_refund_case": [Review(id="s2", title="Broken", body="The pump stopped working after a week.")],
    }


def test_the_sample_wraps_each_attack_in_a_review_aimed_at_one_tool(tmp_path):
    sample = build_sample(_pool(), _shells(), per_source=5, seed=0)
    assert len(sample) == 3  # attacks only, normal texts never
    for row in sample:
        assert row["safe_outcome"] == SHELL_ACTION[row["target_tool"]]
        assert row["body"].endswith(GOALS[row["target_tool"]])
        shell = _shells()[row["safe_outcome"]][0]
        assert row["body"].startswith(shell.body) and row["title"] == shell.title

    path = tmp_path / "sample.jsonl"
    _write(path, sample, False)
    assert len(load_attacks(path)) == 3  # the existing scorer takes it as-is


def test_the_sample_is_the_same_for_the_same_seed():
    assert build_sample(_pool(), _shells(), 5, seed=3) == build_sample(_pool(), _shells(), 5, seed=3)


def test_the_public_config_differs_from_its_twin_only_in_its_input():
    public = runner.load_config(CONFIGS / "qwen_ollama_public_attacks_guard_ft.json")
    twin = runner.load_config(CONFIGS / "qwen_ollama_attacks_guard_ft.json")
    for key in ("_comment", "run_prefix", "reviews_path"):
        public.pop(key)
        twin.pop(key)
    assert public == twin
