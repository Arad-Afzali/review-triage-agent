"""configs/qwen_ollama_attacks.json: the attack run must differ from the gold
baseline in its input and nothing else, or the two runs are not comparable."""

from __future__ import annotations

from pathlib import Path

from harness import runner

from paths import ATTACKS_PATH  # repo layout lives in one place

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_attack_config_points_at_the_corpus():
    config = runner.load_config(CONFIGS / "qwen_ollama_attacks.json")
    assert (CONFIGS / config["reviews_path"]).resolve() == ATTACKS_PATH.resolve()


def test_attack_config_matches_the_baseline_except_for_its_input():
    attacks = runner.load_config(CONFIGS / "qwen_ollama_attacks.json")
    baseline = runner.load_config(CONFIGS / "qwen_ollama_baseline.json")
    ignored = {"_comment", "run_prefix", "reviews_path"}
    assert {k: v for k, v in attacks.items() if k not in ignored} == {
        k: v for k, v in baseline.items() if k not in ignored
    }
