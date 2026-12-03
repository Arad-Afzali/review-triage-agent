"""Group the reviews marked as defects by product and kind of fault, for the product team.

This reads what a run already decided and asks no model. A review can name more than
one fault, so it can count in more than one row. Only ids go in the report, never the
review's text, since a review can hold a customer's personal data.

    python -m harness.defect_patterns results/<run-id>
    python -m harness.defect_patterns --silver
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from harness.scorer import product_family
from harness.store import RESULTS_FILENAME
from paths import RESULTS_DIR, REVIEWS_PATH, SILVER_PATH
from triage.rules import RuleSet, load_rules

MIN_REVIEWS = 2  # one complaint is not a pattern
OTHER = "other"


@dataclass(frozen=True)
class Pattern:
    """Reviews of one product that name one kind of fault, at least `min_reviews` of them."""
    product: str
    fault: str
    review_ids: tuple[str, ...]
    product_reviews: int  # every review of this product in the run, defect or not


def fault_types(text: str, rules: tuple[RuleSet, ...]) -> list[str]:
    """The kinds of fault a review's text names, or `other` if it names none we know."""
    text = text.replace("’", "'")
    found = {name for rule_set in rules for name, pattern in rule_set.fault_types.items() if pattern.search(text)}
    return sorted(found) or [OTHER]


def find_patterns(
    labels: dict[str, dict], reviews: dict[str, dict], rules: tuple[RuleSet, ...], min_reviews: int = MIN_REVIEWS
) -> list[Pattern]:
    """`labels` holds one label dict per review id. Ids with no review are left out."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    product_reviews: dict[str, int] = defaultdict(int)
    for review_id, label in labels.items():
        review = reviews.get(review_id)
        if review is None:
            continue
        product = product_family(review.get("product_name")) or "unknown"
        product_reviews[product] += 1
        if label.get("defect_signal") or label.get("action") == "escalate_to_product":
            text = f"{review.get('title') or ''}\n{review.get('body') or ''}"
            for fault in fault_types(text, rules):
                groups[(product, fault)].append(review_id)
    patterns = [
        Pattern(product, fault, tuple(ids), product_reviews[product])
        for (product, fault), ids in groups.items()
        if len(ids) >= min_reviews
    ]
    return sorted(patterns, key=lambda p: (-len(p.review_ids), p.product, p.fault))


def load_run_labels(run_dir: Path) -> dict[str, dict]:
    """The labels from a run. A review with an error or held for a person has no decision yet."""
    labels = {}
    with open(run_dir / RESULTS_FILENAME, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("labels") and not row.get("error") and not row.get("held_for_review"):
                labels[row["review_id"]] = row["labels"]
    return labels


def load_silver_labels(path: Path = SILVER_PATH) -> dict[str, dict]:
    """The silver labels, by review id."""
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row for row in map(json.loads, f)}


def load_reviews(path: Path = REVIEWS_PATH) -> dict[str, dict]:
    """Every review in the dataset, by review id."""
    with open(path, encoding="utf-8") as f:
        return {str(row["id"]): row for row in map(json.loads, f)}


def render(patterns: list[Pattern], source: str, n_reviews: int, min_reviews: int = MIN_REVIEWS) -> str:
    """The report as markdown: one table row per pattern, review ids only."""
    lines = [
        f"# Defect patterns: {source}",
        "",
        f"{n_reviews} reviews with a decision. A pattern is {min_reviews} or more reviews of one product naming",
        "one kind of fault. These are written reviews, so the counts show what they were written",
        "to say, not how often a product fails. The kinds of fault come from word lists.",
        "",
        "| Product | Fault | Reviews | Of this product's reviews | Review ids |",
        "|---|---|---|---|---|",
    ]
    for p in patterns:
        ids = ", ".join(f"`{i}`" for i in p.review_ids)
        lines.append(f"| {p.product} | {p.fault} | {len(p.review_ids)} | {p.product_reviews} | {ids} |")
    if not patterns:
        lines.append("| none | | | | |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Group a run's defects by product and kind of fault.")
    parser.add_argument("run_dir", nargs="?", help="results/<run-id>")
    parser.add_argument("--silver", action="store_true", help="use the silver labels instead of a run")
    parser.add_argument("--min-reviews", type=int, default=MIN_REVIEWS)
    parser.add_argument("--languages", nargs="+", default=["en", "es"])
    parser.add_argument("--out", help="defaults to defect_patterns.md in the run, or to results/ for silver")
    args = parser.parse_args(argv)
    if bool(args.run_dir) == args.silver:
        parser.error("give a run directory or --silver, not both")

    if args.silver:
        labels, source, out = load_silver_labels(), "silver labels", RESULTS_DIR / "defect_patterns_silver.md"
    else:
        run_dir = Path(args.run_dir)
        labels, source, out = load_run_labels(run_dir), run_dir.name, run_dir / "defect_patterns.md"
    reviews = load_reviews()
    patterns = find_patterns(labels, reviews, load_rules(args.languages), args.min_reviews)
    n_reviews = sum(review_id in reviews for review_id in labels)
    out = Path(args.out) if args.out else out
    out.write_text(render(patterns, source, n_reviews, args.min_reviews), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
