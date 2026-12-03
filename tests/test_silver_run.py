"""scripts/silver_run.py with the stub adapter and agent instead of Qwen, so the
split and the merge are checked without a model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from harness import store

REPO_ROOT = Path(__file__).resolve().parents[1]
STUB_CONFIG = REPO_ROOT / "configs" / "smoke_stub.json"

_spec = importlib.util.spec_from_file_location("silver_run", REPO_ROOT / "scripts" / "silver_run.py")
silver_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(silver_run)


@pytest.fixture
def tmp_results(tmp_path, monkeypatch):
    monkeypatch.setattr(silver_run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(silver_run, "PARTS_DIR", tmp_path / "silver-parts")
    monkeypatch.setattr(silver_run, "CONFIG_PATH", STUB_CONFIG)
    return tmp_path


def run_all(n_parts: int) -> None:
    silver_run.split(n_parts)
    for part in range(1, n_parts + 1):
        silver_run.run_part(part)


def merged_dir(tmp_path: Path) -> Path:
    return next(d for d in tmp_path.glob("qwen-silver-*") if "part" not in d.name)


def test_split_covers_the_non_gold_rows_once(tmp_results):
    silver_run.split(4)
    ids = [i for path in silver_run.part_paths() for i in silver_run.read_ids(path)]
    assert len(silver_run.part_paths()) == 4
    assert len(ids) == len(set(ids)) == len(silver_run.silver_outside_gold())
    assert ids == [str(row["id"]) for row in silver_run.silver_outside_gold()]


def test_split_refuses_to_overwrite_parts(tmp_results):
    silver_run.split(4)
    with pytest.raises(SystemExit):
        silver_run.split(3)


def test_merge_joins_the_parts_in_order(tmp_results):
    run_all(3)
    silver_run.merge()
    merged = merged_dir(tmp_results)
    results = store.RunStore(tmp_results, merged.name).load_results()
    assert [r.review_id for r in results] == [str(row["id"]) for row in silver_run.silver_outside_gold()]
    meta = json.loads((merged / store.META_FILENAME).read_text(encoding="utf-8"))
    assert meta["run_id"] == merged.name
    assert "qwen-silver-part3-" in meta["config"]["reviews_path"]


def test_merge_refuses_a_part_not_run(tmp_results):
    silver_run.split(2)
    silver_run.run_part(1)
    with pytest.raises(SystemExit):
        silver_run.merge()


def test_merge_refuses_an_unfinished_part(tmp_results):
    run_all(2)
    results = silver_run.latest_run(2) / store.RESULTS_FILENAME
    lines = results.read_text(encoding="utf-8").splitlines(keepends=True)
    results.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(SystemExit):
        silver_run.merge()


def test_merge_refuses_a_part_where_every_review_errored(tmp_results):
    run_all(2)
    results_path = silver_run.latest_run(1) / store.RESULTS_FILENAME
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["error"] = "adapter error: connection refused"
    results_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(SystemExit):
        silver_run.merge()


def test_merge_refuses_parts_run_differently(tmp_results):
    run_all(2)
    meta_path = silver_run.latest_run(2) / store.META_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["prompt_hash"] = "something else"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit):
        silver_run.merge()
