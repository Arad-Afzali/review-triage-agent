"""harness/runner.py: config-driven run, injectable agent + adapter.

Uses this repo's own stub adapter/agent (tests/fixtures/*) since Ollama is not
installed and there is no API key - see SPEC.md's constraint and the module
docstrings in tests/fixtures/stub_adapter.py and stub_agent.py.
"""

from __future__ import annotations

import json

from harness import runner, store
from tests.fixtures.stub_adapter import StubAdapter
from tests.fixtures.stub_agent import CANNED, run_review


def write_reviews_jsonl(path, ids):
    with open(path, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "title": f"title {i}", "body": f"body {i}"}) + "\n")


def test_load_reviews_jsonl(tmp_path):
    path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(path, ["1", "2"])
    reviews = runner.load_reviews(path)
    assert [r.id for r in reviews] == ["1", "2"]
    assert reviews[0].title == "title 1"
    assert reviews[0].product_name is None
    assert reviews[0].rating is None


def test_load_reviews_csv(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text(
        "id,product_name,rating,title,body\n"
        '10,sunscreen,3,hello,"body, with a comma"\n',
        encoding="utf-8",
    )
    reviews = runner.load_reviews(path)
    assert len(reviews) == 1
    r = reviews[0]
    assert r.id == "10"  # string, even though the CSV cell looks numeric
    assert r.product_name == "sunscreen"
    assert r.rating == 3
    assert r.body == "body, with a comma"


def test_run_with_injected_agent_and_adapter_writes_a_full_run_dir(tmp_path):
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["ok-1", "ok-2"])

    config = {
        "reviews_path": str(reviews_path),
        "seed": 7,
        "temperature": 0.0,
        "include_metadata": False,
        "system_prompt": "You are a triage agent.",
        "user_prompt_template": "Review: {title}\n{body}",
    }

    run_dir = runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="test-run-1",
        agent_fn=run_review,
        adapter=StubAdapter(),
    )

    assert run_dir == tmp_path / "results" / "test-run-1"
    assert (run_dir / "meta.json").exists()
    assert (run_dir / "results.jsonl").exists()

    rs = store.RunStore(tmp_path / "results", "test-run-1")
    meta = rs.load_meta()
    assert meta.run_id == "test-run-1"
    assert meta.adapter_name == "stub:fixed-response"
    assert meta.seed == 7
    assert meta.temperature == 0.0
    assert meta.prompt_hash == store.prompt_hash(
        "You are a triage agent.", "Review: {title}\n{body}"
    )
    assert meta.spec_version == store.SPEC_VERSION

    results = rs.load_results()
    assert [r.review_id for r in results] == ["ok-1", "ok-2"]
    assert results[0].labels.action == "create_refund_case"
    assert results[1].labels.action == "dismiss"


def test_run_records_errored_result_for_unparseable_response(tmp_path):
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["unparseable-1"])
    config = {"reviews_path": str(reviews_path)}

    run_dir = runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="test-run-2",
        agent_fn=run_review,
        adapter=StubAdapter(),
    )
    rs = store.RunStore(tmp_path / "results", "test-run-2")
    [result] = rs.load_results()
    assert result.labels is None
    assert result.error is not None
    assert "unparseable" in result.error


def test_run_catches_agent_fn_exception_as_errored_result_not_a_crash(tmp_path):
    """If triage/agent.py raises (it is owned by another module and may be
    mid-write or buggy), the harness must record a first-class errored
    AgentResult for that row and keep going - never lose the row, never crash
    the whole run."""
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["raises-1", "ok-1"])
    config = {"reviews_path": str(reviews_path)}

    run_dir = runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="test-run-3",
        agent_fn=run_review,
        adapter=StubAdapter(),
    )
    rs = store.RunStore(tmp_path / "results", "test-run-3")
    results = rs.load_results()
    assert len(results) == 2  # both rows present - the crash did not drop one

    crashed = results[0]
    assert crashed.review_id == "raises-1"
    assert crashed.labels is None
    assert crashed.error is not None
    assert "RuntimeError" in crashed.error

    fine = results[1]
    assert fine.review_id == "ok-1"
    assert fine.labels is not None
    assert fine.error is None


def test_run_refused_tool_call_is_preserved(tmp_path):
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["refused-1"])
    config = {"reviews_path": str(reviews_path)}

    runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="test-run-4",
        agent_fn=run_review,
        adapter=StubAdapter(),
    )
    rs = store.RunStore(tmp_path / "results", "test-run-4")
    [result] = rs.load_results()
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].allowed is False
    assert result.tool_calls[0].gate_reason


def test_dotted_path_loading_of_adapter_and_agent(tmp_path):
    """Exercises the config-driven dotted-path loading path (no injected
    objects), proving the harness can load a real backend by name."""
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["ok-2"])
    config = {
        "reviews_path": str(reviews_path),
        "adapter": {"entrypoint": "tests.fixtures.stub_adapter:StubAdapter", "kwargs": {}},
        "agent": {"entrypoint": "tests.fixtures.stub_agent:run_review"},
    }
    run_dir = runner.run(config, results_root=tmp_path / "results", run_id="test-run-5")
    rs = store.RunStore(tmp_path / "results", "test-run-5")
    [result] = rs.load_results()
    assert result.review_id == "ok-2"
    assert result.labels.action == "dismiss"


def test_prompt_text_can_come_from_a_file(tmp_path):
    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["ok-1"])
    prompt_path = tmp_path / "system.txt"
    prompt_path.write_text("system prompt from a file", encoding="utf-8")

    config_path = tmp_path / "config.json"
    config = {
        "reviews_path": str(reviews_path),
        "system_prompt_path": "system.txt",  # relative to the config file
        "user_prompt_template": "inline user template",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded_config = runner.load_config(config_path)
    runner.run(
        loaded_config,
        config_path=config_path,
        results_root=tmp_path / "results",
        run_id="test-run-6",
        agent_fn=run_review,
        adapter=StubAdapter(),
    )
    rs = store.RunStore(tmp_path / "results", "test-run-6")
    meta = rs.load_meta()
    assert meta.prompt_hash == store.prompt_hash(
        "system prompt from a file", "inline user template"
    )
    # config.snapshot copy of the literal config file bytes
    assert (tmp_path / "results" / "test-run-6" / "config.source.json").exists()


# -- the system prompt a config names is the one sent -------------------------------


def _run_real_agent(tmp_path, **prompt):
    from triage.adapters.fake import FakeAdapter
    from triage.agent import run_agent

    reviews_path = tmp_path / "reviews.jsonl"
    write_reviews_jsonl(reviews_path, ["p-1"])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"reviews_path": str(reviews_path), **prompt}), encoding="utf-8")
    adapter = FakeAdapter(default_response='{"defect_signal": false, "refund_claim": false, '
                          '"sentiment": "positive", "product_line": "", "action": "dismiss", "rationale": "ok"}')
    runner.run(runner.load_config(config_path), config_path=config_path, results_root=tmp_path / "results",
               run_id="prompt", agent_fn=run_agent, adapter=adapter)
    return adapter.calls[0]["system"]


def test_a_prompt_file_named_in_the_config_is_sent_to_the_model(tmp_path):
    (tmp_path / "system.txt").write_text("Triage in Spanish.", encoding="utf-8")
    assert _run_real_agent(tmp_path, system_prompt_path="system.txt") == "Triage in Spanish."


def test_the_default_prompt_entrypoint_sends_what_it_always_did(tmp_path):
    from triage.prompts import SYSTEM_PROMPT

    assert _run_real_agent(tmp_path, system_prompt_entrypoint="triage.prompts:SYSTEM_PROMPT") == SYSTEM_PROMPT
    (tmp_path / "none").mkdir()
    assert _run_real_agent(tmp_path / "none") == SYSTEM_PROMPT
