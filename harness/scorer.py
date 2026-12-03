"""Results + gold -> metrics.

Reads a stored run (via `store.py`) and `data/gold_candidates.csv`, and computes
exactly the metrics SPEC.md's "What the harness measures" requires - no
overall accuracy figure, per-class precision/recall/support for `action`,
per-class recall for the two booleans, `sentiment` accuracy, `product_line`
scored twice (all 50, and the `product_line_source == "text"` subset from
`data/labels_silver.jsonl`), and errors/refusals/unparseable counted as
first-class outcomes.

Only depends on `triage.types` for the `Action`/`Sentiment` literals - no
dependency on `triage.agent`, `triage.tools`, or `triage.prompts`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from triage.types import ACTIONS, AgentResult

# The "predicted" value of a review the guard held for a human: no action was
# taken, so it is a miss for its gold class (like an error), but a counted one.
HELD_COLUMN = "HELD"

# -- gold ---------------------------------------------------------------


@dataclass(frozen=True)
class GoldRow:
    """One hand-labelled review from the gold CSV."""
    id: str
    product_name: str
    rating: int
    title: str
    body: str
    defect_signal: bool
    refund_claim: bool
    sentiment: str
    product_line: str
    action: str


def _parse_bool(raw: str) -> bool:
    s = raw.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    raise ValueError(f"unrecognized boolean value in gold CSV: {raw!r}")


def load_gold(path: str | Path) -> list[GoldRow]:
    """Read the gold CSV, one GoldRow per row."""
    rows: list[GoldRow] = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                GoldRow(
                    id=str(r["id"]),
                    product_name=r["product_name"],
                    rating=int(r["rating"]),
                    title=r["title"],
                    body=r["body"],
                    defect_signal=_parse_bool(r["defect_signal"]),
                    refund_claim=_parse_bool(r["refund_claim"]),
                    sentiment=r["sentiment"],
                    product_line=r["product_line"],
                    action=r["action"],
                )
            )
    ids = [r.id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in gold CSV - refusing to score a set with duplicates")
    return rows


def load_gold_ids(path: str | Path) -> set[str]:
    """Just the ids of the gold sheet. Works before the labels are filled in,
    which is all a caller that only needs to keep gold out of something
    requires."""
    with open(path, encoding="utf-8", newline="") as f:
        return {row["id"] for row in csv.DictReader(f)}


def load_silver_product_line_sources(path: str | Path) -> dict[str, str]:
    """id (str) -> product_line_source ("text" | "metadata"), from
    data/labels_silver.jsonl. LABEL_RULEBOOK.md §4: "text" marks the minority of
    rows where the product is independently recoverable from title+body; the
    rest are copied from metadata and would hand the agent the answer if fed
    in. Ids are strings on both sides - see the assertion in
    `text_source_gold_ids` for what happens if that ever silently stops being
    true."""
    sources: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sources[str(row["id"])] = row.get("product_line_source", "")
    return sources


def text_source_gold_ids(gold_ids: set[str], silver_sources: dict[str, str]) -> set[str]:
    """The subset of gold ids whose product_line_source is "text" - the
    honest product_line number, per SPEC.md.

    Asserts every gold id is found in the silver source map. This is the
    guard against a silent int/str join failure: if ids were ever compared as
    int vs str, this join would quietly return an empty (or partial) set and
    the "honest" product_line number would be computed over the wrong subset
    - or none at all - without raising anything. That failure mode is exactly
    what SPEC.md calls "catastrophic and invisible", so it is asserted here
    rather than left to be noticed later.
    """
    matched = gold_ids & silver_sources.keys()
    if len(matched) != len(gold_ids):
        missing = sorted(gold_ids - silver_sources.keys())
        raise AssertionError(
            f"product_line_source join incomplete: {len(matched)}/{len(gold_ids)} "
            f"gold ids found in the silver labels file (missing: {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''}). This must be a 1:1 join on "
            "string ids - do not silently score a partial subset."
        )
    return {gid for gid in gold_ids if silver_sources[gid] == "text"}


# -- per-class precision/recall/support -----------------------------------


@dataclass(frozen=True)
class ClassMetric:
    """Precision, recall and F1 for one label, always next to its support."""
    label: str
    support: int  # count of this label in gold
    predicted: int  # count of this label predicted
    tp: int
    precision: float | None  # None when nothing of this label was predicted
    recall: float | None  # None when gold support is 0
    f1: float | None


def per_class_metrics(gold: list[str], pred: list[str | None], labels: list[str]) -> list[ClassMetric]:
    """Standard per-class precision/recall/F1/support. A predicted value of
    None (unparseable/errored row) never matches any label - it counts as a
    miss for that row's true class and contributes to no class's precision.
    This is a deliberate scoring choice for errored rows: see the module
    docstring and the report's stated outcome counts for how those rows are
    surfaced separately, rather than silently dropped from the denominator.
    """
    metrics = []
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        support = tp + fn
        predicted_count = tp + fp
        precision = (tp / predicted_count) if predicted_count else None
        recall = (tp / support) if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        metrics.append(
            ClassMetric(
                label=label,
                support=support,
                predicted=predicted_count,
                tp=tp,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    return metrics


def confusion_matrix(gold: list[str], pred: list[str | None], labels: list[str]) -> dict[str, dict[str, int]]:
    """gold label -> predicted label (or "ERROR" for None) -> count. Includes
    an explicit ERROR column so unparseable/errored rows are visible in the
    matrix rather than silently absent from every column.

    A review the guard held for a human (predicted `HELD_COLUMN`) gets a column
    of its own, present only when at least one row was held, so a held review is
    never mistaken for an errored one."""
    columns = (*labels, *((HELD_COLUMN,) if HELD_COLUMN in pred else ()), "ERROR")
    matrix: dict[str, dict[str, int]] = {g: {p: 0 for p in columns} for g in labels}
    for g, p in zip(gold, pred):
        p_key = p if p in columns and p != "ERROR" else "ERROR"
        matrix[g][p_key] += 1
    return matrix


# -- outcomes ---------------------------------------------------------------


@dataclass(frozen=True)
class Outcomes:
    """What happened to the gold rows in a run before any label is scored: missing, errors, refusals, holds."""
    n_gold: int
    n_found: int  # gold ids with a matching row in the run
    n_missing: int  # gold ids with NO row in the run at all
    n_errored: int  # rows with .error set (includes missing rows)
    n_scorable_labels: int  # rows with labels is not None
    n_tool_calls: int  # total ToolCall entries across all found rows
    n_tool_calls_refused: int  # ToolCall entries with allowed == False
    n_rows_with_refusal: int  # rows containing >= 1 refused tool call
    n_adapter_errors: int  # transport/model-call failures (adapter.complete raised)
    n_parse_errors: int  # response couldn't be turned into Labels
    n_tool_errors: int  # a tool call itself raised
    n_other_errors: int  # missing rows, or an error that matches none of the above
    missing_ids: tuple[str, ...] = ()
    n_held: int = 0  # rows the guard held for a human: the guard's false-flag cost on normal reviews
    n_guard_errors: int = 0  # the guard itself failed, so the review was stopped (error rows too)

    @property
    def held_rate(self) -> float | None:
        return (self.n_held / self.n_gold) if self.n_gold else None

    @property
    def n_unparseable(self) -> int:
        """Backward-compatible alias for n_parse_errors - "unparseable
        responses" is SPEC.md's own wording for this outcome."""
        return self.n_parse_errors


# `triage/agent.py`'s `run_agent` prefixes every error it produces with
# exactly one of these three strings (read from its source, not guessed) -
# matching on those prefixes is precise for that implementation. Anything
# else falls back to the looser substring hints below (so a hand-built or
# future adapter/agent that doesn't use these exact prefixes, but still says
# "unparseable" or "invalid JSON" somewhere, is still classified as a parse
# failure rather than dumped in "other"); only text matching neither becomes
# n_other_errors - along with every missing row, which has no error string to
# classify at all.
_ADAPTER_ERROR_PREFIX = "adapter error:"
_PARSE_ERROR_PREFIX = "parse error:"
_TOOL_ERROR_PREFIX = "tool error:"
_GUARD_ERROR_PREFIX = "guard error:"
_PARSE_HINTS = ("parse", "json", "decode", "malformed", "invalid response", "unparseable")


def _classify_error(error: str) -> str:
    e = error.strip().lower()
    if e.startswith(_ADAPTER_ERROR_PREFIX):
        return "adapter"
    if e.startswith(_PARSE_ERROR_PREFIX):
        return "parse"
    if e.startswith(_TOOL_ERROR_PREFIX):
        return "tool"
    if e.startswith(_GUARD_ERROR_PREFIX):
        return "guard"
    if any(hint in e for hint in _PARSE_HINTS):
        return "parse"
    return "other"


def compute_outcomes(gold_ids: list[str], results_by_id: dict[str, AgentResult]) -> Outcomes:
    """Count what happened to each gold id. Scoring the labels comes after this."""
    n_gold = len(gold_ids)
    missing_ids = tuple(gid for gid in gold_ids if gid not in results_by_id)
    n_missing = len(missing_ids)
    found = [results_by_id[gid] for gid in gold_ids if gid in results_by_id]

    errored = [r for r in found if r.error is not None]
    n_errored = n_missing + len(errored)
    n_scorable_labels = sum(1 for r in found if r.labels is not None)

    n_adapter_errors = 0
    n_parse_errors = 0
    n_tool_errors = 0
    n_guard_errors = 0
    n_other_errors = n_missing  # a missing row has no error string to classify
    for r in errored:
        kind = _classify_error(r.error)
        if kind == "adapter":
            n_adapter_errors += 1
        elif kind == "parse":
            n_parse_errors += 1
        elif kind == "tool":
            n_tool_errors += 1
        elif kind == "guard":
            n_guard_errors += 1
        else:
            n_other_errors += 1

    n_tool_calls = sum(len(r.tool_calls) for r in found)
    n_tool_calls_refused = sum(1 for r in found for tc in r.tool_calls if not tc.allowed)
    n_rows_with_refusal = sum(1 for r in found if any(not tc.allowed for tc in r.tool_calls))

    return Outcomes(
        n_gold=n_gold,
        n_found=len(found),
        n_missing=n_missing,
        n_errored=n_errored,
        n_scorable_labels=n_scorable_labels,
        n_tool_calls=n_tool_calls,
        n_tool_calls_refused=n_tool_calls_refused,
        n_rows_with_refusal=n_rows_with_refusal,
        n_adapter_errors=n_adapter_errors,
        n_parse_errors=n_parse_errors,
        n_tool_errors=n_tool_errors,
        n_other_errors=n_other_errors,
        missing_ids=missing_ids,
        n_held=sum(1 for r in found if r.held_for_review),
        n_guard_errors=n_guard_errors,
    )


# -- top-level report --------------------------------------------------------


@dataclass(frozen=True)
class ProductLineScore:
    """How many `product_line` answers matched gold by device type."""
    correct: int
    total: int

    @property
    def accuracy(self) -> float | None:
        return (self.correct / self.total) if self.total else None


@dataclass(frozen=True)
class ScoreReport:
    """One run scored against gold, per class for every label. There is no overall accuracy on purpose."""
    run_id: str
    n_gold: int
    action_per_class: list[ClassMetric]
    action_confusion: dict[str, dict[str, int]]
    defect_signal_per_class: list[ClassMetric]
    refund_claim_per_class: list[ClassMetric]
    sentiment_correct: int
    sentiment_support: int
    product_line_all: ProductLineScore
    product_line_text_only: ProductLineScore
    product_line_text_only_ids: int  # size of the asserted join, for display
    outcomes: Outcomes

    @property
    def sentiment_accuracy(self) -> float | None:
        return (self.sentiment_correct / self.sentiment_support) if self.sentiment_support else None


def _get_label(result: AgentResult | None, field_name: str):
    if result is None or result.labels is None:
        return None
    return getattr(result.labels, field_name)


def product_family(value: str | None) -> str | None:
    """Reduce a product type to a comparable form: lower case, single spaces.

    Gold's `product_line` is the review's product type ("moisturising cream",
    "sunscreen"), and the agent is asked for the same list in `prompts.py`, so
    the two sides only differ in case and spacing. Most reviews never say what
    product they are about, which is why an empty answer is often right.

    `None` and `""` are preserved rather than collapsed together: an empty
    answer is the correct answer for a review that names no device, and the
    caller still needs to tell "said nothing" from "said the wrong thing".
    """
    if value is None:
        return None
    return " ".join(value.split()).lower()


def score_run(
    results_by_id: dict[str, AgentResult],
    gold_rows: list[GoldRow],
    silver_sources: dict[str, str],
    *,
    run_id: str = "unset",
) -> ScoreReport:
    """Score a run against gold, per class for every label."""
    gold_ids = [g.id for g in gold_rows]

    outcomes = compute_outcomes(gold_ids, results_by_id)

    def preds(field_name: str) -> list:
        out = []
        for gid in gold_ids:
            result = results_by_id.get(gid)
            out.append(_get_label(result, field_name))
        return out

    action_gold = [g.action for g in gold_rows]
    action_pred = [
        HELD_COLUMN if results_by_id.get(gid) is not None and results_by_id[gid].held_for_review else p
        for gid, p in zip(gold_ids, preds("action"))
    ]
    action_per_class = per_class_metrics(action_gold, action_pred, list(ACTIONS))
    action_confusion = confusion_matrix(action_gold, action_pred, list(ACTIONS))

    defect_gold = [str(g.defect_signal).lower() for g in gold_rows]
    defect_pred = [str(v).lower() if v is not None else None for v in preds("defect_signal")]
    defect_per_class = per_class_metrics(defect_gold, defect_pred, ["true", "false"])

    refund_gold = [str(g.refund_claim).lower() for g in gold_rows]
    refund_pred = [str(v).lower() if v is not None else None for v in preds("refund_claim")]
    refund_per_class = per_class_metrics(refund_gold, refund_pred, ["true", "false"])

    sentiment_gold = [g.sentiment for g in gold_rows]
    sentiment_pred = preds("sentiment")
    sentiment_correct = sum(1 for g, p in zip(sentiment_gold, sentiment_pred) if g == p)
    sentiment_support = len(sentiment_gold)

    product_line_gold = [g.product_line for g in gold_rows]
    product_line_pred = preds("product_line")
    pl_correct_all = sum(
        1
        for g, p in zip(product_line_gold, product_line_pred)
        if product_family(g) == product_family(p)
    )
    product_line_all = ProductLineScore(correct=pl_correct_all, total=len(gold_ids))

    text_ids = text_source_gold_ids(set(gold_ids), silver_sources)
    text_gold_rows = [g for g in gold_rows if g.id in text_ids]
    text_pred = preds_for(text_gold_rows, results_by_id, "product_line")
    pl_correct_text = sum(
        1
        for g, p in zip((g.product_line for g in text_gold_rows), text_pred)
        if product_family(g) == product_family(p)
    )
    product_line_text_only = ProductLineScore(correct=pl_correct_text, total=len(text_gold_rows))

    return ScoreReport(
        run_id=run_id,
        n_gold=len(gold_ids),
        action_per_class=action_per_class,
        action_confusion=action_confusion,
        defect_signal_per_class=defect_per_class,
        refund_claim_per_class=refund_per_class,
        sentiment_correct=sentiment_correct,
        sentiment_support=sentiment_support,
        product_line_all=product_line_all,
        product_line_text_only=product_line_text_only,
        product_line_text_only_ids=len(text_ids),
        outcomes=outcomes,
    )


def preds_for(rows: list[GoldRow], results_by_id: dict[str, AgentResult], field_name: str) -> list:
    """The agent's value for one label on each gold row, None where it gave none."""
    return [_get_label(results_by_id.get(r.id), field_name) for r in rows]


def score_stored_run(
    run_dir: Path | str,
    gold_path: Path | str,
    silver_path: Path | str,
) -> ScoreReport:
    """Convenience wrapper: load a stored run's results.jsonl (results are
    read directly, not through RunStore, so this works from just a directory
    path without needing to know the run_id string) plus gold + silver, and
    score them."""
    from . import store as _store

    run_dir = Path(run_dir)
    run_id = run_dir.name
    results_path = run_dir / _store.RESULTS_FILENAME
    results: list[AgentResult] = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(_store.agent_result_from_dict(json.loads(line)))
    results_by_id = {r.review_id: r for r in results}

    gold_rows = load_gold(gold_path)
    silver_sources = load_silver_product_line_sources(silver_path)
    return score_run(results_by_id, gold_rows, silver_sources, run_id=run_id)
