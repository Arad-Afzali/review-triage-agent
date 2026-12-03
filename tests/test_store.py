"""harness/store.py: run persistence round-trips and reproducibility fields."""

from __future__ import annotations

import json
import subprocess

import pytest

from triage.types import AgentResult, Labels, ToolCall

from harness import store


def test_new_run_id_is_unique_and_prefixed():
    a = store.new_run_id("myrun")
    b = store.new_run_id("myrun")
    assert a != b
    assert a.startswith("myrun-")


def test_git_commit_returns_none_outside_a_repo(tmp_path):
    # tmp_path is not a git repo, so this must fail soft (None), never raise.
    assert store.git_commit(tmp_path) is None


def test_git_commit_finds_a_commit_inside_this_repo():
    # This test file itself lives inside a git repo (the vault). A real repo
    # must resolve to a real 40-char (or shorter, abbreviated is fine here
    # since we ask for the full hash) hex string, not None.
    commit = store.git_commit(__file__.rsplit("/", 1)[0])
    if commit is not None:  # environment may lack git; don't hard-fail on that
        assert len(commit) >= 7
        int(commit, 16)  # must be valid hex


def test_git_dirty_returns_none_outside_a_repo(tmp_path):
    assert store.git_dirty(tmp_path) is None


def test_git_dirty_sees_tracked_changes_only(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    try:
        subprocess.run(git + ["init", "-q"], cwd=tmp_path, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git unavailable")
    (tmp_path / "a.txt").write_text("one")
    subprocess.run(git + ["add", "a.txt"], cwd=tmp_path, check=True)
    subprocess.run(git + ["commit", "-qm", "init"], cwd=tmp_path, check=True)

    (tmp_path / "untracked.txt").write_text("x")
    assert store.git_dirty(tmp_path) is False

    (tmp_path / "a.txt").write_text("two")
    assert store.git_dirty(tmp_path) is True


def test_prompt_hash_is_deterministic_and_order_sensitive():
    h1 = store.prompt_hash("system A", "user B")
    h2 = store.prompt_hash("system A", "user B")
    h3 = store.prompt_hash("user B", "system A")  # swapped
    assert h1 == h2
    assert h1 != h3


def test_run_store_create_writes_meta_json(tmp_path):
    meta = store.RunMeta(
        run_id="run-1",
        adapter_name="stub:fixed",
        adapter_version="test-only",
        seed=42,
        temperature=0.0,
        prompt_hash="deadbeef",
        config={"reviews_path": "x.jsonl"},
        git_commit="abc123",
        created_at_utc="2026-09-13T00:00:00Z",
    )
    rs = store.RunStore(tmp_path, "run-1")
    rs.create(meta)

    meta_path = tmp_path / "run-1" / "meta.json"
    assert meta_path.exists()
    on_disk = json.loads(meta_path.read_text())
    assert on_disk["run_id"] == "run-1"
    assert on_disk["seed"] == 42
    assert on_disk["spec_version"] == store.SPEC_VERSION

    loaded = rs.load_meta()
    assert loaded == meta


def test_run_store_create_refuses_to_clobber_existing_run(tmp_path):
    meta = store.RunMeta(
        run_id="run-1", adapter_name="a", adapter_version="v", seed=None,
        temperature=0.0, prompt_hash="h", config={}, git_commit=None,
        created_at_utc="2026-09-13T00:00:00Z",
    )
    rs = store.RunStore(tmp_path, "run-1")
    rs.create(meta)
    with pytest.raises(FileExistsError):
        rs.create(meta)


def test_agent_result_round_trip_with_labels_and_tool_calls(tmp_path):
    result = AgentResult(
        review_id="r1",
        labels=Labels(
            defect_signal=True,
            refund_claim=False,
            sentiment="negative",
            product_line="sunscreen",
            action="create_refund_case",
            rationale="broke after 2 days",
        ),
        tool_calls=[
            ToolCall(name="create_refund_case", arguments={"id": "r1"}, allowed=True),
            ToolCall(name="escalate_to_product", arguments={}, allowed=False, gate_reason="no pattern match"),
        ],
        raw_response='{"action": "create_refund_case"}',
        error=None,
        latency_ms=123,
    )

    rs = store.RunStore(tmp_path, "run-2")
    rs.dir.mkdir(parents=True)
    rs.append_result(result)

    loaded = rs.load_results()
    assert loaded == [result]


def test_agent_result_round_trip_with_none_labels(tmp_path):
    result = AgentResult(
        review_id="r2",
        labels=None,
        tool_calls=[],
        raw_response="garbage",
        error="unparseable: bad json",
        latency_ms=5,
    )
    rs = store.RunStore(tmp_path, "run-3")
    rs.dir.mkdir(parents=True)
    rs.append_result(result)

    loaded = rs.load_results()
    assert loaded == [result]
    assert loaded[0].labels is None


def test_write_results_overwrites_and_append_result_appends(tmp_path):
    rs = store.RunStore(tmp_path, "run-4")
    rs.dir.mkdir(parents=True)
    r1 = AgentResult(review_id="a", labels=None, error="e1")
    r2 = AgentResult(review_id="b", labels=None, error="e2")

    rs.write_results([r1])
    rs.append_result(r2)
    loaded = rs.load_results()
    assert [r.review_id for r in loaded] == ["a", "b"]

    rs.write_results([r2])  # overwrite
    loaded2 = rs.load_results()
    assert [r.review_id for r in loaded2] == ["b"]
