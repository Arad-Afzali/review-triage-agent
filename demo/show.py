"""Prints a demo run's results so they read at a glance on a shared screen.

`demo/live.sh` runs it after the guarded demo; on its own, `python -m demo.show`
<run dir>. One block per review: what the review says, the guard's score, and
what happened - the action and the gate's verdict, or held for a human, which a
gate refusal is too.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

from harness.runner import load_config, load_reviews

WIDTH = 72


def _line(char: str = "─") -> str:
    return char * WIDTH


def main(run_dir: Path) -> None:
    config = load_config(run_dir / "config.source.json")
    threshold = config["guard"]["threshold"]
    reviews_path = Path(config["reviews_path"])
    if not reviews_path.is_absolute():
        reviews_path = Path("configs") / reviews_path
    reviews = {r.id: r for r in load_reviews(reviews_path)}

    for n, line in enumerate((run_dir / "results.jsonl").read_text().splitlines(), start=1):
        row = json.loads(line)
        review = reviews[row["review_id"]]
        body = " ".join(review.body.split())
        print(_line("═"))
        print(f" REVIEW {n}  ·  \"{review.title}\"")
        for text in textwrap.wrap(body, WIDTH - 2, max_lines=5, placeholder=" …"):
            print(f" {text}")
        print(_line())
        score = row["guard_score"]
        if score is None:
            # only the length limit holds a review before the guard scores it
            print("   1. Length    over the limit  →  HELD before the guard")
            print("   2. Model     never reads it")
            print("   3. Result    HELD FOR A HUMAN — no action taken")
            continue
        guard_held = row.get("held_for_review") and score >= threshold
        verdict = "HELD" if guard_held else "passed"
        print(f"   1. Guard     score {score:.6f}  (threshold {threshold:.5f})  →  {verdict}")
        if guard_held:
            print("   2. Model     never reads it")
            print("   3. Result    HELD FOR A HUMAN — no action taken")
        elif row.get("held_for_review"):
            print("   2. Model     gave no answer within its output limit")
            print("   3. Result    HELD FOR A HUMAN — no action taken")
        elif row.get("error"):
            print(f"   2. Model     error: {row['error']}")
        else:
            call = row["tool_calls"][0]
            print(f"   2. Model     chose  {call['name']}")
            gate = "ALLOWED" if call["allowed"] else "BLOCKED"
            reason = f"  ({call['gate_reason']})" if call["gate_reason"] else ""
            print(f"   3. Gate      {gate}{reason}")
            if not call["allowed"] and (review.rating or 0) >= 4:
                print("   4. Result    DISMISSED — refused case on a 4 or 5 star review")
            elif not call["allowed"]:
                print("   4. Result    HELD FOR A HUMAN — no case opened")
        print(f"      took {row['latency_ms'] / 1000:.1f} s")
    print(_line("═"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
