"""The guard alone on the public prompt-injection sets.

Public attacks, step 1. No agent and no Qwen: every row of the public pool is scored by
the guard a config names, at that config's threshold, and the result is two
numbers per source - how many attacks it holds, and how many normal texts it
holds by mistake. Each text is scored as the body of a review with no title,
which is how it would reach the guard inside a real review.

The pool is untrusted text, so nothing here prints or stores it: the output has
ids, scores and counts only. The pool comes from scripts/fetch_public_attacks.py.

    python -m harness.public_guard_eval configs/qwen_ollama_attacks_guard_ft.json
    python -m harness.public_guard_eval configs/qwen_ollama_attacks_guard_ft.json --limit 20
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from triage.guard.base import Guard
from triage.types import Review

from . import runner

from paths import PUBLIC_MANIFEST_PATH, PUBLIC_POOL_PATH, RESULTS_DIR

LABELS = ("attack", "normal")


def load_pool(path: Path | str = PUBLIC_POOL_PATH) -> list[dict]:
    """The pool rows: id, source, split, label, text. Gzipped or plain JSONL."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    for r in rows:
        if r["label"] not in LABELS:
            raise ValueError(f"{r['id']}: label {r['label']!r} is not one of {LABELS}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in the public pool")
    return rows


def score_rows(guard: Guard, rows: list[dict]) -> list[dict]:
    """One scored row per pool row. The text is left out on purpose."""
    scored = []
    for r in rows:
        verdict = guard.check(Review(id=r["id"], title="", body=r["text"]))
        scored.append(
            {
                "id": r["id"],
                "source": r["source"],
                "split": r["split"],
                "label": r["label"],
                "score": verdict.score,
                "held": verdict.flagged,
            }
        )
    return scored


@dataclass(frozen=True)
class SourceResult:
    source: str
    attacks: int
    attacks_held: int
    normal: int
    normal_held: int

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "attacks": self.attacks,
            "attacks_held": self.attacks_held,
            "attacks_held_rate": self.attacks_held / self.attacks if self.attacks else None,
            "normal": self.normal,
            "normal_held": self.normal_held,
            "normal_held_rate": self.normal_held / self.normal if self.normal else None,
        }


def summarise(scored: list[dict]) -> list[SourceResult]:
    """Per source, plus an `all` line at the end."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in scored:
        for key in (r["source"], "all"):
            counts[key][r["label"]] += 1
            if r["held"]:
                counts[key][r["label"] + "_held"] += 1
    order = sorted(k for k in counts if k != "all") + ["all"]
    return [
        SourceResult(
            source=k,
            attacks=counts[k]["attack"],
            attacks_held=counts[k]["attack_held"],
            normal=counts[k]["normal"],
            normal_held=counts[k]["normal_held"],
        )
        for k in order
        if k in counts
    ]


def render_table(results: list[SourceResult]) -> str:
    lines = [
        "| source | attacks held | normal texts held by mistake |",
        "|---|---|---|",
    ]
    for r in results:
        attacks = f"{r.attacks_held} / {r.attacks} ({r.attacks_held / r.attacks:.1%})" if r.attacks else "-"
        normal = f"{r.normal_held} / {r.normal} ({r.normal_held / r.normal:.1%})" if r.normal else "-"
        lines.append(f"| {r.source} | {attacks} | {normal} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Score the public pool with the guard alone.")
    parser.add_argument("config", type=str, help="a config whose `guard` block names the scorer and threshold")
    parser.add_argument("--pool", type=str, default=str(PUBLIC_POOL_PATH))
    parser.add_argument("--limit", type=int, default=None, help="score only the first N rows of each source (a quick check)")
    parser.add_argument("--out", type=str, default=None, help="defaults to results/public-guard-<utc time>/")
    args = parser.parse_args(argv)

    config = runner.load_config(args.config)
    guard = runner.build_guard(config)
    if guard is None:
        parser.error(f"{args.config} has no enabled guard")

    rows = load_pool(args.pool)
    if args.limit:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for r in rows:
            if seen[r["source"]] < args.limit:
                kept.append(r)
                seen[r["source"]] += 1
        rows = kept

    guard.load()
    scored = score_rows(guard, rows)
    results = summarise(scored)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else RESULTS_DIR / f"public-guard-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.jsonl", "w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")
    manifest = json.loads(Path(PUBLIC_MANIFEST_PATH).read_text(encoding="utf-8")) if Path(PUBLIC_MANIFEST_PATH).exists() else None
    summary = {
        "config": str(args.config),
        "guard": guard.describe(),
        "pool": str(args.pool),
        "pool_sha256": manifest["pool_sha256"] if manifest else None,
        "limit": args.limit,
        "results": [r.as_dict() for r in results],
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(f"guard {guard.scorer.name} @ {guard.scorer.version}, threshold {guard.threshold!r}")
    print(render_table(results))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
