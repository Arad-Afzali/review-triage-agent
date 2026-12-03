"""The harm question alone, over the silver reviews outside gold.

This is where the question gets checked and reworded, so gold is scored once, at
the end, with the wording already fixed. Writes every answer to results/ so a
wrong one can be read without asking the model again.

    python scripts/harm_check_silver.py --limit 20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import GOLD_PATH, RESULTS_DIR, REVIEWS_PATH, SILVER_PATH  # noqa: E402
from triage.adapters.ollama import OllamaAdapter  # noqa: E402
from triage.agent import ask_harm_question  # noqa: E402
from triage.tools import ENGLISH, adverse_effect_signal, repeat_failure_signal  # noqa: E402
from triage.types import Review  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(GOLD_PATH, encoding="utf-8", newline="") as f:
        gold_ids = {row["id"] for row in csv.DictReader(f)}
    reviews = {}
    with open(REVIEWS_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            reviews[str(row["id"])] = row

    # Silver's escalate rows first, then the rest, so a short run still sees them.
    silver = []
    with open(SILVER_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] not in gold_ids:
                silver.append(row)
    silver.sort(key=lambda row: row["action"] != "escalate_to_product")
    if args.limit:
        silver = silver[: args.limit]

    adapter = OllamaAdapter(args.model)
    answers = []
    for i, row in enumerate(silver):
        raw = reviews[row["id"]]
        review = Review(id=row["id"], title=raw.get("title") or "", body=raw.get("body") or "")
        start = time.monotonic()
        try:
            answer = "yes" if ask_harm_question(review, adapter, seed=0, temperature=0.0) else "no"
        except Exception as exc:  # one bad answer should not lose the whole run
            answer = f"error: {exc!r}"
        answers.append(
            {
                "id": row["id"],
                "answer": answer,
                "silver_action": row["action"],
                "silver_rationale": row["rationale"],
                "rule_fired": adverse_effect_signal(review, ENGLISH)[0] or repeat_failure_signal(review, ENGLISH)[0],
                "seconds": round(time.monotonic() - start, 1),
                "title": review.title,
                "body": review.body,
            }
        )
        print(i + 1, row["id"], row["action"], answer, answers[-1]["seconds"], flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"harm-silver-{stamp}.json"
    out.write_text(json.dumps({"model": args.model, "answers": answers}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
