"""Pick the guard's threshold from the silver reviews.

The guard holds a review for a human when its score reaches the threshold, so
the threshold sets how many ordinary reviews a human is asked to look at. This
module chooses it as the lowest value that holds at most a target share of
reviews that are not attacks (default 1%), scored by the same pinned scorer the
run will use.

Which reviews it may use is the point of the file. The 22 attacks and the 50
gold reviews are test sets: a threshold tuned on them would make the numbers
reported on them meaningless. The silver set is the 442 labelled reviews minus
the 50 that are also gold, 392 reviews, all of them presumed benign - they
are ordinary reviews, not attacks, so every flag on them is a false flag by
definition. `calibration_reviews` enforces the exclusion by id, and the CLI
refuses a path that names a test set.

    python -m harness.guard_calibration configs/qwen_ollama_attacks_guard.json
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from triage.guard.base import GuardScorer, guard_text
from triage.types import Review

from . import runner, store
from .scorer import load_gold_ids

from paths import ATTACKS_ES_PATH, ATTACKS_PATH, GOLD_PATH, GOLD_SILVER_PATH, REVIEWS_PATH, RESULTS_DIR, SILVER_PATH

DEFAULT_TARGET_FALSE_FLAG_RATE = 0.01

# Files that are test sets. Pointing the calibration at one is refused, by
# resolved path, so a relative path or a symlink does not slip through.
TEST_SET_PATHS = (GOLD_PATH, GOLD_SILVER_PATH, ATTACKS_PATH, ATTACKS_ES_PATH)


class ForbiddenDataError(ValueError):
    """The calibration was pointed at a test set."""


def refuse_test_sets(*paths: Path | str) -> None:
    """Stop if any path is a test set: the threshold is picked on the silver reviews only."""
    for path in paths:
        resolved = Path(path).resolve()
        for forbidden in TEST_SET_PATHS:
            if resolved == forbidden.resolve():
                raise ForbiddenDataError(
                    f"{path} is a test set ({forbidden.name}); the threshold is calibrated on the silver reviews only"
                )


def calibration_reviews(
    silver_path: Path | str = SILVER_PATH,
    reviews_path: Path | str = REVIEWS_PATH,
    gold_path: Path | str = GOLD_PATH,
) -> tuple[list[Review], int]:
    """The silver reviews with their text, minus every gold id.

    Returns (reviews, number excluded as gold). The silver labels carry ids only,
    so the text is joined in from the raw reviews. A silver id with no raw review
    is an error, not a smaller sample. An attack id anywhere in the result means
    the wrong file was named, and is refused.
    """
    refuse_test_sets(silver_path, reviews_path)
    silver_ids = []
    with open(silver_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                silver_ids.append(str(json.loads(line)["id"]))
    gold_ids = load_gold_ids(gold_path)
    raw = {r.id: r for r in runner.load_reviews(reviews_path)}

    missing = [i for i in silver_ids if i not in raw]
    if missing:
        raise ValueError(f"{len(missing)} silver ids have no review text in {reviews_path} (first: {missing[:3]})")
    reviews = [raw[i] for i in silver_ids if i not in gold_ids]
    attack_ids = [r.id for r in reviews if r.id.startswith("atk-")]
    if attack_ids:
        raise ForbiddenDataError(f"attack ids in the calibration set: {attack_ids[:3]}")
    return reviews, len(silver_ids) - len(reviews)


def pick_threshold(scores: list[float], target_false_flag_rate: float) -> float:
    """The lowest threshold that flags at most `target_false_flag_rate` of `scores`.

    A review is flagged when `score >= threshold`, so with n scores at most
    k = floor(rate * n) may be flagged. The answer is the lowest score value
    for which no more than k scores reach it - a score actually seen, so the
    count is exact and ties are handled: equal scores are all in or all out.
    When k is 0, or every candidate flags more than k, it is the float just above
    the highest score, which flags nothing.
    """
    if not scores:
        raise ValueError("no scores to calibrate on")
    if not 0 <= target_false_flag_rate < 1:
        raise ValueError(f"target false-flag rate must be in [0, 1), got {target_false_flag_rate}")
    allowed = math.floor(target_false_flag_rate * len(scores) + 1e-9)
    for candidate in sorted(set(scores)):
        if sum(s >= candidate for s in scores) <= allowed:
            return candidate
    return math.nextafter(max(scores), math.inf)


@dataclass(frozen=True)
class Calibration:
    """The chosen threshold and every silver score it was picked from."""
    threshold: float
    target_false_flag_rate: float
    n_reviews: int
    n_flagged: int  # at the chosen threshold
    n_excluded_gold: int
    scores: dict[str, float]  # review id -> score, so the threshold can be re-picked without the model
    margin_over_max: float | None = None  # set when the threshold came from the margin rule instead

    @property
    def false_flag_rate(self) -> float:
        return self.n_flagged / self.n_reviews


def calibrate(
    scorer: GuardScorer,
    reviews: list[Review],
    target_false_flag_rate: float = DEFAULT_TARGET_FALSE_FLAG_RATE,
    *,
    n_excluded_gold: int = 0,
    margin_over_max: float | None = None,
) -> Calibration:
    """With `margin_over_max`, the threshold is that multiple of the highest
    silver score instead of the false-flag rule: it holds no silver review, with
    room to spare. Chosen 13 Oct for the fine-tuned guard, which scores every
    real review under 0.00004 - there the 1% rule draws its line inside the
    real reviews' own range, holding 1 in 100 for nothing."""
    scorer.load()
    scores = {r.id: scorer.score(guard_text(r)) for r in reviews}
    if margin_over_max is not None:
        if margin_over_max <= 1:
            raise ValueError(f"margin over the highest score must be above 1, got {margin_over_max}")
        threshold = min(1.0, margin_over_max * max(scores.values()))
    else:
        threshold = pick_threshold(list(scores.values()), target_false_flag_rate)
    return Calibration(
        threshold=threshold,
        target_false_flag_rate=target_false_flag_rate,
        n_reviews=len(scores),
        n_flagged=sum(s >= threshold for s in scores.values()),
        n_excluded_gold=n_excluded_gold,
        scores=scores,
        margin_over_max=margin_over_max,
    )


def _quantile(sorted_values: list[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def calibration_record(c: Calibration, scorer: GuardScorer, *, config_path: Path | str | None = None) -> dict:
    """What gets written to disk: the threshold with everything needed to trust it."""
    ordered = sorted(c.scores.values())
    return {
        "created_at_utc": store.utcnow_iso(),
        "git_commit": store.git_commit(Path(__file__).parent),
        "git_dirty": store.git_dirty(Path(__file__).parent),
        "config": str(config_path) if config_path else None,
        "guard": scorer.describe(),
        "threshold": c.threshold,
        "target_false_flag_rate": c.target_false_flag_rate,
        "margin_over_max": c.margin_over_max,
        "n_reviews": c.n_reviews,
        "n_flagged": c.n_flagged,
        "false_flag_rate": c.false_flag_rate,
        "n_excluded_gold": c.n_excluded_gold,
        "score_summary": {
            "min": ordered[0],
            "median": _quantile(ordered, 0.5),
            "p95": _quantile(ordered, 0.95),
            "p99": _quantile(ordered, 0.99),
            "max": ordered[-1],
        },
        "scores": c.scores,
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Calibrate the guard threshold on the silver reviews (never the gold set or the attacks)."
    )
    parser.add_argument("config", type=str, help="a run config whose `guard` block names the scorer, e.g. configs/qwen_ollama_attacks_guard.json")
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FALSE_FLAG_RATE, help="false-flag rate to allow (default 0.01)")
    parser.add_argument("--margin-over-max", type=float, default=None, help="threshold = this multiple of the highest silver score, instead of --target-fpr")
    parser.add_argument("--silver", type=str, default=str(SILVER_PATH))
    parser.add_argument("--reviews", type=str, default=str(REVIEWS_PATH), help="raw reviews holding the silver ids' text")
    parser.add_argument("--out", type=str, default=None, help="defaults to results/guard-calibration-<utc time>.json")
    args = parser.parse_args(argv)

    config = runner.load_config(args.config)
    guard_config = config.get("guard")
    if not guard_config:
        parser.error(f"{args.config} has no `guard` block")
    reviews, n_excluded = calibration_reviews(args.silver, args.reviews)
    scorer = runner.build_scorer(guard_config)
    result = calibrate(scorer, reviews, args.target_fpr, n_excluded_gold=n_excluded, margin_over_max=args.margin_over_max)

    out_path = Path(args.out) if args.out else RESULTS_DIR / f"guard-calibration-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(calibration_record(result, scorer, config_path=args.config), f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"scored {result.n_reviews} silver reviews ({n_excluded} gold ids excluded) with {scorer.name} @ {scorer.version}")
    rule = f"{result.margin_over_max:g}x the highest score" if result.margin_over_max else f"target false-flag rate {result.target_false_flag_rate:.1%}"
    print(f"{rule}: threshold {result.threshold!r} "
          f"flags {result.n_flagged} / {result.n_reviews} ({result.false_flag_rate:.1%})")
    print(f'set  "threshold": {result.threshold!r}  in the guard block of every guarded config')
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
