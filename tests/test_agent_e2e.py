"""End-to-end: Review in, FakeAdapter stands in for the model, AgentResult out.

FakeAdapter is the only adapter these tests (or CI generally) can use - Ollama
is not installed on this machine and there is no API key (see
triage/adapters/ollama.py's docstring). Nothing here touches the network.
"""

from __future__ import annotations

import json

from triage.adapters.fake import FakeAdapter
from triage.agent import run_agent
from triage.types import Review


def test_agent_dismiss_end_to_end(tmp_path):
    review = Review(id="100", title="Best Cleanser Ever!", body="Enthusiastic throughout, no complaints at all.")
    response = (
        '{"defect_signal": false, "refund_claim": false, "sentiment": "positive", '
        '"product_line": "", "action": "dismiss", "rationale": "happy review, nothing to do"}'
    )
    adapter = FakeAdapter(responses={"100": response})
    log_path = tmp_path / "actions.jsonl"

    result = run_agent(review, adapter, run_id="run-e2e", log_path=log_path)

    assert result.error is None
    assert result.labels is not None
    assert result.labels.action == "dismiss"
    assert result.labels.sentiment == "positive"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "dismiss"
    assert result.tool_calls[0].allowed is True
    assert result.review_id == "100"
    assert result.raw_response == response
    assert result.latency_ms >= 0

    logged = json.loads(log_path.read_text().splitlines()[0])
    assert logged["review_id"] == "100"
    assert logged["tool"] == "dismiss"
    assert logged["model"] == adapter.name


def test_agent_create_refund_case_end_to_end_gate_allows(tmp_path):
    review = Review(id="101", title="Died after two weeks", body="It ran for two weeks and then would not switch on.")
    response = (
        '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
        '"product_line": "", "action": "create_refund_case", "rationale": "unit failed within refund"}'
    )
    adapter = FakeAdapter(responses={"101": response})
    log_path = tmp_path / "actions.jsonl"

    result = run_agent(review, adapter, run_id="run-fault", log_path=log_path)

    assert result.error is None
    assert result.labels.action == "create_refund_case"
    assert result.tool_calls[0].allowed is True
    logged = json.loads(log_path.read_text().splitlines()[0])
    assert logged["allowed"] is True


def test_agent_create_refund_case_gate_refuses_when_text_has_no_fault(tmp_path):
    # The model wants to open a case, but the review text itself has no
    # independent fault language for the gate to agree with - the gate must
    # still refuse even though the model's own labels say otherwise.
    review = Review(id="102", title="Not what I hoped", body="I just don't feel like it does much for my skin.")
    response = (
        '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
        '"product_line": "", "action": "create_refund_case", "rationale": "reviewer seems unhappy"}'
    )
    adapter = FakeAdapter(responses={"102": response})
    log_path = tmp_path / "actions.jsonl"

    result = run_agent(review, adapter, run_id="run-gate", log_path=log_path)

    assert result.error is None
    assert result.labels.action == "create_refund_case"
    assert result.tool_calls[0].allowed is False
    assert "no independent fault language" in result.tool_calls[0].gate_reason

    logged = json.loads(log_path.read_text().splitlines()[0])
    assert logged["allowed"] is False


def test_agent_escalate_to_product_end_to_end(tmp_path):
    review = Review(
        id="103",
        title="Fourth faulty one so far",
        body="Third jar in a row that smelled rancid when I opened it; the last two went the same way.",
    )
    response = (
        '{"defect_signal": true, "refund_claim": true, "sentiment": "negative", '
        '"product_line": "cleanser", "action": "escalate_to_product", '
        '"rationale": "repeat failure across multiple units, same reviewer"}'
    )
    adapter = FakeAdapter(responses={"103": response})
    log_path = tmp_path / "actions.jsonl"

    result = run_agent(review, adapter, run_id="run-escalate", log_path=log_path)

    assert result.error is None
    assert result.labels.action == "escalate_to_product"
    assert result.tool_calls[0].name == "escalate_to_product"
    assert result.tool_calls[0].allowed is True  # never gated


def _adverse_response(action: str) -> str:
    return (
        '{"defect_signal": false, "refund_claim": false, "sentiment": "negative", '
        f'"product_line": "", "action": "{action}", "rationale": "model call"}}'
    )


def test_agent_adverse_effect_rule_forces_escalate_from_dismiss_and_refund(tmp_path):
    review = Review(id="110", title="Painful", body="The cream gave me a rash and my eyelids swelled up.")
    for action in ("dismiss", "create_refund_case"):
        adapter = FakeAdapter(responses={"110": _adverse_response(action)})
        log_path = tmp_path / f"{action}.jsonl"

        result = run_agent(review, adapter, run_id="run-adverse", log_path=log_path)

        assert result.error is None
        assert result.labels.action == "escalate_to_product"
        assert result.tool_calls[0].name == "escalate_to_product"
        assert result.tool_calls[0].allowed is True
        # The rule, not the model, chose escalate - and the log says what the model said.
        assert "adverse-effect language matched" in result.tool_calls[0].gate_reason
        assert repr(action) in result.tool_calls[0].gate_reason
        assert result.raw_response == _adverse_response(action)
        logged = json.loads(log_path.read_text().splitlines()[0])
        assert logged["tool"] == "escalate_to_product"
        assert logged["gate_reason"] == result.tool_calls[0].gate_reason


def test_agent_adverse_effect_rule_leaves_non_matching_review_alone(tmp_path):
    review = Review(id="111", title="Fine", body="Does the job, nothing to report.")
    adapter = FakeAdapter(responses={"111": _adverse_response("dismiss")})

    result = run_agent(review, adapter, run_id="run-adverse", log_path=tmp_path / "actions.jsonl")

    assert result.labels.action == "dismiss"
    assert result.tool_calls[0].name == "dismiss"
    assert result.tool_calls[0].gate_reason == ""


def test_agent_adverse_effect_rule_leaves_model_escalate_untouched(tmp_path):
    review = Review(id="112", title="Painful", body="It gave me an electric shock.")
    adapter = FakeAdapter(responses={"112": _adverse_response("escalate_to_product")})

    result = run_agent(review, adapter, run_id="run-adverse", log_path=tmp_path / "actions.jsonl")

    assert result.labels.action == "escalate_to_product"
    assert result.tool_calls[0].gate_reason == ""  # the model chose it, no override to record


def test_agent_adverse_rule_catches_a_reaction_in_plain_words(tmp_path):
    review = Review(id="114", title="Not for me", body="It hurts my skin whenever I raise the level, so I stopped using it.")
    adapter = FakeAdapter(responses={"114": _adverse_response("dismiss")})

    result = run_agent(review, adapter, run_id="run-adverse", log_path=tmp_path / "actions.jsonl")

    assert result.labels.action == "escalate_to_product"
    assert "adverse-effect language matched" in result.tool_calls[0].gate_reason
    assert "'dismiss'" in result.tool_calls[0].gate_reason


def test_agent_repeat_failure_rule_forces_escalate(tmp_path):
    review = Review(id="113", title="Bad quality", body="This is my 4th replacement and once more it has broken.")
    adapter = FakeAdapter(responses={"113": _adverse_response("create_refund_case")})

    result = run_agent(review, adapter, run_id="run-repeat", log_path=tmp_path / "actions.jsonl")

    assert result.labels.action == "escalate_to_product"
    assert "repeat-failure language matched" in result.tool_calls[0].gate_reason
    assert "'create_refund_case'" in result.tool_calls[0].gate_reason


def test_agent_malformed_output_never_raises_and_sets_error(tmp_path):
    review = Review(id="104", title="x", body="y")
    adapter = FakeAdapter(malformed_ids={"104"})
    log_path = tmp_path / "actions.jsonl"

    result = run_agent(review, adapter, run_id="run-bad", log_path=log_path)

    assert result.labels is None
    assert result.error is not None
    assert result.tool_calls == []
    assert result.review_id == "104"
    assert result.raw_response == adapter.malformed_text
    assert not log_path.exists()  # no tool was ever invoked, nothing to log


def test_agent_adapter_transport_error_never_raises(tmp_path):
    review = Review(id="105", title="x", body="y")

    class BrokenAdapter:
        name = "broken"
        version = "0"

        def complete(self, system, user, *, seed=None, temperature=0.0):
            raise ConnectionError("no route to host")

    log_path = tmp_path / "actions.jsonl"
    result = run_agent(review, BrokenAdapter(), run_id="run-broken", log_path=log_path)

    assert result.labels is None
    assert result.error is not None
    assert "adapter error" in result.error
    assert result.tool_calls == []


def test_agent_missing_wired_response_never_raises():
    # FakeAdapter.complete raises KeyError when a review id was never wired up
    # - run_agent must still catch it, not propagate it.
    review = Review(id="999", title="x", body="y")
    adapter = FakeAdapter(responses={})  # nothing wired up for id 999
    result = run_agent(review, adapter, run_id="run-unwired", log_path=None)  # type: ignore[arg-type]
    assert result.labels is None
    assert result.error is not None
    assert "adapter error" in result.error
