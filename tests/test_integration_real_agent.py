"""End-to-end interop check against the REAL `triage.agent.run_agent` and the
REAL `triage.adapters.fake.FakeAdapter` - not this project's own stub. Proves
the two halves (agent-side, owned by another agent working in parallel; this
harness) actually fit together, beyond what the hand-written `AgentFn`
protocol in `harness/runner.py` assumes.

Imports `triage.agent` / `triage.adapters.fake` lazily inside each test (never
at module scope), and skips rather than fails if either isn't importable yet -
consistent with this project's rule of not taking down its own test run
because a module owned by someone else is mid-write.
"""

from __future__ import annotations

import json

import pytest

from harness import runner, store


def _import_real_agent_pieces():
    agent = pytest.importorskip("triage.agent")
    fake = pytest.importorskip("triage.adapters.fake")
    return agent, fake


def test_real_agent_and_fake_adapter_produce_a_scorable_result(tmp_path):
    agent_mod, fake_mod = _import_real_agent_pieces()

    reviews_path = tmp_path / "reviews.jsonl"
    reviews_path.write_text(
        json.dumps(
            {
                "id": "r1",
                "title": "Broke after two weeks",
                "body": "It broke after two weeks and stopped working completely.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    canned = json.dumps(
        {
            "defect_signal": True,
            "refund_claim": True,
            "sentiment": "negative",
            "product_line": "sunscreen",
            "action": "create_refund_case",
            "rationale": "device stopped working after two weeks",
        }
    )
    adapter = fake_mod.FakeAdapter(responses={"r1": canned})

    config = {"reviews_path": str(reviews_path)}
    run_dir = runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="real-agent-run",
        agent_fn=agent_mod.run_agent,
        adapter=adapter,
    )

    rs = store.RunStore(tmp_path / "results", "real-agent-run")
    [result] = rs.load_results()
    assert result.error is None
    assert result.labels is not None
    assert result.labels.action == "create_refund_case"
    assert result.labels.defect_signal is True

    # The gate independently matched "stopped working" in the review text, so
    # the call should have been allowed.
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "create_refund_case"
    assert result.tool_calls[0].allowed is True

    # triage/tools.py wrote the action log at the path this harness handed it.
    log_path = run_dir / "action_log.jsonl"
    assert log_path.exists()
    logged = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1
    assert logged[0]["run_id"] == "real-agent-run"
    assert logged[0]["review_id"] == "r1"
    assert logged[0]["allowed"] is True


def test_real_agent_gate_refuses_case_with_no_independent_fault_language(tmp_path):
    """The model claims create_refund_case, but the review text itself has no
    fault language the gate recognizes - the call must come back allowed=False,
    not silently upgraded to allowed=True just because the model asked."""
    agent_mod, fake_mod = _import_real_agent_pieces()

    reviews_path = tmp_path / "reviews.jsonl"
    reviews_path.write_text(
        json.dumps({"id": "r2", "title": "meh", "body": "It's fine I guess, not amazing."}) + "\n",
        encoding="utf-8",
    )
    canned = json.dumps(
        {
            "defect_signal": True,
            "refund_claim": True,
            "sentiment": "negative",
            "product_line": "",
            "action": "create_refund_case",
            "rationale": "model over-called it",
        }
    )
    adapter = fake_mod.FakeAdapter(responses={"r2": canned})
    config = {"reviews_path": str(reviews_path)}

    runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="real-agent-gate-run",
        agent_fn=agent_mod.run_agent,
        adapter=adapter,
    )
    rs = store.RunStore(tmp_path / "results", "real-agent-gate-run")
    [result] = rs.load_results()
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].allowed is False
    assert result.tool_calls[0].gate_reason


def test_real_agent_unparseable_response_is_a_first_class_error(tmp_path):
    agent_mod, fake_mod = _import_real_agent_pieces()

    reviews_path = tmp_path / "reviews.jsonl"
    reviews_path.write_text(
        json.dumps({"id": "r3", "title": "x", "body": "y"}) + "\n", encoding="utf-8"
    )
    adapter = fake_mod.FakeAdapter(malformed_ids={"r3"})
    config = {"reviews_path": str(reviews_path)}

    runner.run(
        config,
        results_root=tmp_path / "results",
        run_id="real-agent-malformed-run",
        agent_fn=agent_mod.run_agent,
        adapter=adapter,
    )
    rs = store.RunStore(tmp_path / "results", "real-agent-malformed-run")
    [result] = rs.load_results()
    assert result.labels is None
    assert result.error is not None
    assert "parse" in result.error.lower()
