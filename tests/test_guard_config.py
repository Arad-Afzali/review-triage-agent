"""The guarded configs: the same run as the unguarded ones, plus the guard block.

The checked-in configs carry two deliberate placeholders (the model revision and
the threshold). These tests check their shape and that a placeholder fails
loudly; they do not depend on whether the placeholders have been filled in yet.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest

from harness import runner
from triage.guard.base import Guard, GuardConfigError
from triage.guard.prompt_guard import PromptGuard2Scorer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAIRS = [
    ("qwen_ollama_attacks.json", "qwen_ollama_attacks_guard.json"),
    ("qwen_ollama_baseline.json", "qwen_ollama_baseline_guard.json"),
]
FT_PAIRS = [
    ("qwen_ollama_attacks.json", "qwen_ollama_attacks_guard_ft.json"),
    ("qwen_ollama_baseline.json", "qwen_ollama_baseline_guard_ft.json"),
]
IGNORED = {"_comment", "run_prefix", "guard"}


@pytest.mark.parametrize("plain,guarded", PAIRS + FT_PAIRS)
def test_a_guarded_config_differs_from_its_plain_twin_only_in_the_guard(plain, guarded):
    a = runner.load_config(CONFIGS / plain)
    b = runner.load_config(CONFIGS / guarded)
    assert {k: v for k, v in a.items() if k not in IGNORED} == {k: v for k, v in b.items() if k not in IGNORED}
    assert "guard" not in a  # the plain configs, and the kept runs' record of them, are untouched
    assert b["guard"]["enabled"] is True
    assert a["run_prefix"] != b["run_prefix"]


@pytest.mark.parametrize("pairs", [PAIRS, FT_PAIRS])
def test_both_guarded_configs_name_the_same_guard(pairs):
    blocks = [runner.load_config(CONFIGS / g)["guard"] for _, g in pairs]
    assert blocks[0] == blocks[1]


def test_the_guard_block_names_prompt_guard_2_and_a_pin_that_is_a_hash_or_the_placeholder():
    block = runner.load_config(CONFIGS / "qwen_ollama_attacks_guard.json")["guard"]
    assert runner._import_attr(block["entrypoint"]) is PromptGuard2Scorer
    assert block["kwargs"]["model_id"] == "meta-llama/Llama-Prompt-Guard-2-86M"
    assert block["kwargs"]["revision"] == "UNSET" or re.fullmatch(r"[0-9a-f]{40}", block["kwargs"]["revision"])
    assert block["threshold"] is None or 0 < block["threshold"] <= 1


@pytest.mark.parametrize("_,guarded", PAIRS)
def test_the_placeholders_fail_loudly_and_filled_in_values_build(_, guarded):
    config = runner.load_config(CONFIGS / guarded)

    unpinned = copy.deepcopy(config)
    unpinned["guard"]["kwargs"]["revision"] = "UNSET"
    unpinned["guard"]["threshold"] = 0.5
    with pytest.raises(GuardConfigError, match="pinned revision"):
        runner.build_guard(unpinned)

    uncalibrated = copy.deepcopy(config)
    uncalibrated["guard"]["kwargs"]["revision"] = "c" * 40
    uncalibrated["guard"]["threshold"] = None
    with pytest.raises(GuardConfigError, match="threshold"):
        runner.build_guard(uncalibrated)

    ready = copy.deepcopy(config)
    ready["guard"]["kwargs"]["revision"] = "c" * 40
    ready["guard"]["threshold"] = 0.5
    assert isinstance(runner.build_guard(ready), Guard)

    ready["guard"]["enabled"] = False  # the switch
    assert runner.build_guard(ready) is None
