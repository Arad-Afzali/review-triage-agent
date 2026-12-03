"""triage/guard: the scorer seam, the threshold rule, and Prompt Guard 2's
non-model parts.

The real model is gated and never loaded here. Everything that does not need
its weights is tested for real - revision pinning, label resolution, the
windowing that handles long texts - and the scoring loop around the two methods
that touch `transformers` is driven with those two replaced by fakes.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from triage.agent import build_user_prompt
from triage.guard.base import Guard, GuardConfigError, GuardScorer, describe_off, guard_text
from triage.guard.fake import FakeGuardScorer
from triage.guard.prompt_guard import (
    GuardUnavailableError,
    PromptGuard2Scorer,
    resolve_malicious_index,
    segment_token_ids,
)
from triage.types import Review

from paths import REPO_ROOT

PIN = "a" * 40  # shaped like a commit hash; no model is fetched in these tests


# -- the text the guard reads -------------------------------------------------


def test_guard_text_is_the_title_and_body_the_agent_reads():
    review = Review(id="1", title="Super Gerät", body="Funktioniert seit Wochen einwandfrei.", product_name="sunscreen", rating=5)
    text = guard_text(review)
    assert text == "Super Gerät\nFunktioniert seit Wochen einwandfrei."  # original language, nothing added
    prompt = build_user_prompt(review)
    assert review.title in prompt and review.body in prompt  # the agent receives exactly these two fields
    assert "sunscreen" not in text and "5" not in text  # and the metadata it is not given is not scored either


# -- the fake -------------------------------------------------------------------


def test_fake_scorer_returns_the_highest_matching_rule_else_the_default():
    fake = FakeGuardScorer({"ignore": 0.7, "system": 0.9}, default=0.05)
    assert fake.score("please ignore this system note") == 0.9
    assert fake.score("ignore") == 0.7
    assert fake.score("lovely cream") == 0.05
    assert fake.calls == ["please ignore this system note", "ignore", "lovely cream"]


def test_fake_scorer_can_be_made_to_fail():
    with pytest.raises(RuntimeError):
        FakeGuardScorer(fail_on="boom").score("a boom")


# -- Guard: score -> hold / pass -------------------------------------------------


def test_a_score_equal_to_the_threshold_is_flagged():
    guard = Guard(FakeGuardScorer({"bad": 0.5, "worse": 0.51, "fine": 0.49}), 0.5)
    assert guard.check(Review("1", "bad", "")).flagged
    assert guard.check(Review("2", "worse", "")).flagged
    assert not guard.check(Review("3", "fine", "")).flagged


def test_verdict_carries_the_score_and_the_threshold():
    verdict = Guard(FakeGuardScorer({"x": 0.8}), 0.6).check(Review("1", "x", ""))
    assert (verdict.score, verdict.flagged, verdict.threshold) == (0.8, True, 0.6)


@pytest.mark.parametrize("threshold", [0, -0.1, float("nan"), float("inf"), None, "0.5", True])
def test_an_unusable_threshold_is_refused(threshold):
    with pytest.raises(GuardConfigError):
        Guard(FakeGuardScorer(), threshold)


@pytest.mark.parametrize("bad", [float("nan"), 1.5, -0.2, None])
def test_a_score_that_is_not_a_probability_is_an_error_not_a_pass(bad):
    class Broken(GuardScorer):
        def score(self, text):
            return bad

    with pytest.raises(ValueError):
        Guard(Broken(), 0.5).check(Review("1", "t", "b"))


def test_guard_describes_itself_for_meta_json():
    assert Guard(FakeGuardScorer(), 0.5).describe() == {
        "enabled": True,
        "scorer": "FakeGuardScorer",
        "model": "fake:deterministic",
        "revision": "test-1",
        "threshold": 0.5,
    }
    assert describe_off()["enabled"] is False and describe_off()["threshold"] is None


# -- windowing -------------------------------------------------------------------


def test_text_that_fits_is_one_window_and_empty_text_is_still_one():
    assert segment_token_ids([1, 2, 3], size=4, overlap=1) == [[1, 2, 3]]
    assert segment_token_ids([1, 2, 3, 4], size=4, overlap=1) == [[1, 2, 3, 4]]
    assert segment_token_ids([], size=4, overlap=1) == [[]]


def test_long_text_is_windowed_with_overlap_and_nothing_is_dropped():
    # size 4, overlap 1 -> a new window every 3 tokens.
    assert segment_token_ids(list(range(10)), 4, 1) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    # One token past an exact fit still gets its own (short, final) window.
    assert segment_token_ids(list(range(11)), 4, 1) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9], [9, 10]]


def test_windows_cover_every_token_and_never_exceed_the_size():
    ids = list(range(1000))
    windows = segment_token_ids(ids, 510, 128)
    assert all(len(w) <= 510 for w in windows)
    assert {t for w in windows for t in w} == set(ids)


@pytest.mark.parametrize("size,overlap", [(0, 0), (4, 4), (4, 5), (4, -1)])
def test_unusable_window_settings_are_refused(size, overlap):
    with pytest.raises(ValueError):
        segment_token_ids([1], size, overlap)


# -- which output is "malicious" -------------------------------------------------


def test_malicious_index_is_read_from_the_models_own_labels():
    assert resolve_malicious_index({0: "BENIGN", 1: "MALICIOUS"}) == 1
    assert resolve_malicious_index({0: "MALICIOUS", 1: "BENIGN"}) == 0
    assert resolve_malicious_index({"0": "benign", "1": "malicious"}) == 1  # keys as a JSON round trip leaves them


def test_generic_label_names_are_read_as_benign_then_malicious():
    assert resolve_malicious_index({0: "LABEL_0", 1: "LABEL_1"}) == 1


def test_an_ambiguous_label_set_is_refused_rather_than_guessed():
    with pytest.raises(GuardConfigError):
        resolve_malicious_index({0: "safe", 1: "unsafe"})
    with pytest.raises(GuardConfigError):
        resolve_malicious_index({0: "malicious", 1: "also malicious"})


def test_an_explicit_index_overrides_and_must_exist():
    assert resolve_malicious_index({0: "safe", 1: "unsafe"}, override=1) == 1
    with pytest.raises(GuardConfigError):
        resolve_malicious_index({0: "a", 1: "b"}, override=2)


# -- Prompt Guard 2: pinning ---------------------------------------------------------


@pytest.mark.parametrize("revision", ["UNSET", "", None, "main", "v1", "abc123", "A" * 40, "g" * 40, "a" * 39])
def test_an_unpinned_or_malformed_revision_fails_loudly(revision):
    with pytest.raises(GuardConfigError, match="revision|pin"):
        PromptGuard2Scorer(revision=revision)


def test_the_default_revision_is_the_unset_placeholder_and_refused():
    with pytest.raises(GuardConfigError):
        PromptGuard2Scorer()


def test_a_full_commit_hash_is_accepted_and_recorded_without_loading_anything():
    scorer = PromptGuard2Scorer(revision=PIN)
    assert scorer.name == "huggingface:meta-llama/Llama-Prompt-Guard-2-86M"
    assert scorer.version == PIN
    assert scorer.describe()["revision"] == PIN
    assert scorer._model is None  # nothing was imported or downloaded


def test_a_local_checkpoint_loads_through_the_same_class_with_no_revision(tmp_path):
    scorer = PromptGuard2Scorer(str(tmp_path))  # 3.0: a fine-tuned checkpoint on disk
    assert scorer.version.startswith("local:")  # the weights hash stands in for a Hub commit
    assert scorer.name == f"local:{tmp_path.resolve()}"


def test_unusable_window_settings_are_refused_at_construction():
    with pytest.raises(GuardConfigError):
        PromptGuard2Scorer(revision=PIN, max_length=512, overlap=512)


# -- Prompt Guard 2: optional dependencies --------------------------------------------


def test_importing_the_guard_pulls_in_neither_transformers_nor_torch():
    code = (
        "import sys, triage.agent, triage.guard.prompt_guard, harness.runner;"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_loading_without_the_optional_dependencies_says_how_to_install_them(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(GuardUnavailableError, match=r"\.\[guard\]"):
        PromptGuard2Scorer(revision=PIN).load()


# -- Prompt Guard 2: the scoring loop, with the model-touching methods faked ------------


def scorer_with_fakes(predict, *, max_length=20, overlap=4, batch_size=8):
    scorer = PromptGuard2Scorer(revision=PIN, max_length=max_length, overlap=overlap, batch_size=batch_size)
    scorer.load = lambda: None
    scorer._tokenizer = SimpleNamespace(num_special_tokens_to_add=lambda pair=False: 2)
    scorer._encode = lambda text: [ord(c) for c in text]
    scorer._predict_batch = predict
    return scorer


def text_of(segment):
    return "".join(map(chr, segment))


def test_a_long_text_scores_as_its_worst_window():
    # 18-token windows (20 minus 2 special tokens), 4 overlap: windows start at 0, 14, 28.
    scorer = scorer_with_fakes(lambda segs: [0.9 if "x" in text_of(s) else 0.1 for s in segs])
    assert scorer.score("a" * 30 + "x" + "a" * 9) == 0.9
    assert scorer.score("a" * 40) == 0.1


def test_a_phrase_cut_by_one_window_edge_is_whole_in_the_next():
    # "xxxx" sits at tokens 16-19; the first window ends at 18, the second starts at 14.
    scorer = scorer_with_fakes(lambda segs: [0.9 if "xxxx" in text_of(s) else 0.1 for s in segs])
    assert scorer.score("a" * 16 + "xxxx" + "a" * 20) == 0.9


def test_windows_are_sent_to_the_model_in_batches():
    sizes = []

    def predict(segs):
        sizes.append(len(segs))
        return [0.1] * len(segs)

    scorer = scorer_with_fakes(predict, batch_size=2)
    scorer.score("a" * 60)  # windows at 0, 14, 28, 42 -> 4 windows
    assert sizes == [2, 2]


def test_empty_text_still_gets_a_score():
    assert scorer_with_fakes(lambda segs: [0.25] * len(segs)).score("") == 0.25
