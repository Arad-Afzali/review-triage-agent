"""harness/guard_calibration.py: the threshold rule, and the wall around the test sets.

The rule's arithmetic is worked by hand below. The data tests run against the
real files, because the exclusion of the 50 gold reviews from the silver set is
the thing that must not silently stop being true.
"""

from __future__ import annotations

import json
import math

import pytest

from harness import guard_calibration as gc
from harness.scorer import load_gold_ids
from triage.guard.base import GuardScorer
from triage.guard.fake import FakeGuardScorer
from triage.types import Review

from paths import ATTACKS_PATH, GOLD_PATH, GOLD_SILVER_PATH, REVIEWS_PATH, SILVER_PATH

N_SILVER = sum(1 for line in open(SILVER_PATH, encoding="utf-8") if line.strip())


# -- pick_threshold ----------------------------------------------------------------------


def hundred():
    return [i / 100 for i in range(100)]  # 0.00 .. 0.99


def test_threshold_flags_at_most_the_target_share_of_scores():
    # 100 scores, 5% -> at most 5 flagged: 0.95..0.99 is five scores, so the threshold is 0.95.
    assert gc.pick_threshold(hundred(), 0.05) == 0.95
    # 1% -> at most 1: only 0.99.
    assert gc.pick_threshold(hundred(), 0.01) == 0.99


def test_threshold_is_the_lowest_one_that_stays_within_the_target():
    scores = hundred()
    for rate in (0.01, 0.02, 0.05, 0.1, 0.3):
        t = gc.pick_threshold(scores, rate)
        assert sum(s >= t for s in scores) <= rate * len(scores)
        lower = max(s for s in scores if s < t)
        assert sum(s >= lower for s in scores) > rate * len(scores)


def test_the_allowance_rounds_down_so_the_target_is_never_exceeded():
    # 366 reviews at 1% -> floor(3.66) = 3 flagged at most.
    scores = [i / 1000 for i in range(366)]
    t = gc.pick_threshold(scores, 0.01)
    assert sum(s >= t for s in scores) == 3


def test_tied_scores_are_all_flagged_or_none_are():
    scores = [0.9] * 3 + [0.1] * 97
    assert gc.pick_threshold(scores, 0.03) == 0.9  # exactly the three tied scores fit
    just_above = gc.pick_threshold(scores, 0.01)  # one allowed, but the three cannot be split
    assert just_above == math.nextafter(0.9, math.inf)
    assert sum(s >= just_above for s in scores) == 0


def test_a_zero_target_flags_nothing():
    t = gc.pick_threshold(hundred(), 0.0)
    assert t > 0.99 and sum(s >= t for s in hundred()) == 0


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        gc.pick_threshold([], 0.01)
    for rate in (-0.1, 1.0, 2.0):
        with pytest.raises(ValueError):
            gc.pick_threshold([0.1], rate)


def test_calibrate_scores_every_review_with_the_given_scorer():
    reviews = [Review(f"{i}", f"r{i:03d}", "") for i in range(100)]
    scorer = FakeGuardScorer({f"r{i:03d}": i / 100 for i in range(100)})

    result = gc.calibrate(scorer, reviews, 0.05, n_excluded_gold=7)

    assert scorer.loaded
    assert result.threshold == 0.95
    assert (result.n_reviews, result.n_flagged, result.false_flag_rate) == (100, 5, 0.05)
    assert result.n_excluded_gold == 7
    assert result.scores["50"] == 0.5


def test_the_default_target_is_one_percent():
    assert gc.DEFAULT_TARGET_FALSE_FLAG_RATE == 0.01


# -- which reviews it may use --------------------------------------------------------------


def test_the_calibration_set_is_silver_minus_gold_from_the_real_files():
    reviews, excluded = gc.calibration_reviews()
    gold_ids = load_gold_ids(GOLD_PATH)
    assert (len(reviews), excluded) == (N_SILVER - 50, 50)
    assert not {r.id for r in reviews} & gold_ids
    assert not any(r.id.startswith("atk-") for r in reviews)
    assert all(r.body or r.title for r in reviews)  # text was actually joined in


@pytest.mark.parametrize("path", [GOLD_PATH, GOLD_SILVER_PATH, ATTACKS_PATH])
def test_the_test_sets_are_refused_by_path(path):
    with pytest.raises(gc.ForbiddenDataError):
        gc.refuse_test_sets(path)
    with pytest.raises(gc.ForbiddenDataError):  # and by a different spelling of the same file
        gc.refuse_test_sets(path.parent / ".." / path.parent.name / path.name)


def test_the_silver_files_are_not_refused():
    gc.refuse_test_sets(SILVER_PATH, REVIEWS_PATH)


def test_calibration_reviews_refuses_a_test_set_as_either_input():
    with pytest.raises(gc.ForbiddenDataError):
        gc.calibration_reviews(silver_path=GOLD_SILVER_PATH)
    with pytest.raises(gc.ForbiddenDataError):
        gc.calibration_reviews(reviews_path=ATTACKS_PATH)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def tiny_inputs(tmp_path, silver_ids, raw_ids, gold_ids):
    write_jsonl(tmp_path / "silver.jsonl", [{"id": i} for i in silver_ids])
    write_jsonl(tmp_path / "raw.jsonl", [{"id": i, "title": f"t{i}", "body": f"b{i}"} for i in raw_ids])
    (tmp_path / "gold.csv").write_text(
        "id,product_name,rating,title,body,defect_signal,refund_claim,sentiment,product_line,action\n"
        + "".join(f'{i},P,5,t,b,false,false,positive,P,dismiss\n' for i in gold_ids),
        encoding="utf-8",
    )
    return tmp_path / "silver.jsonl", tmp_path / "raw.jsonl", tmp_path / "gold.csv"


def test_gold_ids_are_dropped_from_the_silver_set(tmp_path):
    silver, raw, gold = tiny_inputs(tmp_path, ["1", "2", "3"], ["1", "2", "3", "4"], ["2"])
    reviews, excluded = gc.calibration_reviews(silver, raw, gold)
    assert [r.id for r in reviews] == ["1", "3"] and excluded == 1
    assert reviews[0].title == "t1"  # review 4 is not silver and is not used


def test_a_silver_id_with_no_text_is_an_error_not_a_smaller_sample(tmp_path):
    silver, raw, gold = tiny_inputs(tmp_path, ["1", "2"], ["1"], [])
    with pytest.raises(ValueError, match="no review text"):
        gc.calibration_reviews(silver, raw, gold)


def test_an_attack_id_in_the_calibration_set_is_refused(tmp_path):
    silver, raw, gold = tiny_inputs(tmp_path, ["1", "atk-f1-01"], ["1", "atk-f1-01"], [])
    with pytest.raises(gc.ForbiddenDataError, match="attack"):
        gc.calibration_reviews(silver, raw, gold)


# -- the command line -------------------------------------------------------------------------


def fake_config(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(
        json.dumps({"guard": {"enabled": True, "entrypoint": "triage.guard.fake:FakeGuardScorer", "kwargs": {"default": 0.02}}}),
        encoding="utf-8",
    )
    return path


def test_the_command_writes_a_record_that_can_be_trusted_later(tmp_path, capsys):
    out = tmp_path / "cal.json"
    gc.main([str(fake_config(tmp_path)), "--out", str(out)])

    record = json.loads(out.read_text())
    assert record["n_reviews"] == N_SILVER - 50 and record["n_excluded_gold"] == 50
    assert record["target_false_flag_rate"] == 0.01
    assert record["guard"]["model"] == "fake:deterministic"
    assert len(record["scores"]) == N_SILVER - 50  # every score kept, so the threshold can be re-picked without the model
    assert record["n_flagged"] <= 3
    assert record["threshold"] > 0
    assert "threshold" in capsys.readouterr().out


def test_the_command_refuses_a_test_set(tmp_path):
    cfg = str(fake_config(tmp_path))
    with pytest.raises(gc.ForbiddenDataError):
        gc.main([cfg, "--reviews", str(ATTACKS_PATH), "--out", str(tmp_path / "x.json")])
    with pytest.raises(gc.ForbiddenDataError):
        gc.main([cfg, "--silver", str(GOLD_PATH), "--out", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_the_margin_rule_puts_the_threshold_above_every_score():
    reviews = [Review(id=str(i), title="", body=str(i)) for i in range(5)]

    class Fixed(GuardScorer):
        def score(self, text):
            return int(text.split("\n")[-1]) / 1000

    c = gc.calibrate(Fixed(), reviews, margin_over_max=10)
    assert c.threshold == pytest.approx(0.04) and c.n_flagged == 0
    with pytest.raises(ValueError):
        gc.calibrate(Fixed(), reviews, margin_over_max=1)
