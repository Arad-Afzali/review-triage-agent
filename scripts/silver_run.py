"""The agent over the 392 silver reviews outside gold, in parts.

One run takes about 2 hours. Every review is run on its own at seed 0 and
temperature 0, so running the reviews in parts and joining them gives the same
answers as one long run. The merge refuses parts made from different code, a
different prompt or a different model, since those would not be one run.

    python scripts/silver_run.py split --parts 4
    python scripts/silver_run.py run 1        # then 2, 3, 4, whenever the laptop is free
    python scripts/silver_run.py merge
    python -m harness.defect_patterns results/<the merged run>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import store  # noqa: E402
from harness.runner import load_config, run  # noqa: E402
from paths import GOLD_PATH, REPO_ROOT, RESULTS_DIR, REVIEWS_PATH, SILVER_PATH  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "qwen_ollama_silver.json"
PARTS_DIR = RESULTS_DIR / "silver-parts"
# What may differ between two parts of one run. Everything else in meta.json must match.
PER_PART = {"run_id", "created_at_utc"}
PER_PART_CONFIG = {"reviews_path", "run_prefix"}


def silver_outside_gold() -> list[dict]:
    """The silver reviews that are not in gold, in the silver file's order."""
    with open(GOLD_PATH, encoding="utf-8", newline="") as f:
        gold_ids = {row["id"] for row in csv.DictReader(f)}
    with open(SILVER_PATH, encoding="utf-8") as f:
        silver_ids = [json.loads(line)["id"] for line in f]
    reviews = {}
    with open(REVIEWS_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            reviews[str(row["id"])] = row
    return [reviews[review_id] for review_id in silver_ids if review_id not in gold_ids]


def part_paths() -> list[Path]:
    return sorted(PARTS_DIR.glob("part-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))


def read_ids(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [str(json.loads(line)["id"]) for line in f if line.strip()]


def latest_run(part: int) -> Path | None:
    runs = sorted(RESULTS_DIR.glob(f"qwen-silver-part{part}-*"))
    return runs[-1] if runs else None


def split(n_parts: int) -> None:
    if PARTS_DIR.exists():
        sys.exit(f"{PARTS_DIR} already exists. Delete it to split again.")
    reviews = silver_outside_gold()
    PARTS_DIR.mkdir(parents=True)
    size = -(-len(reviews) // n_parts)  # rounded up, so no review is left over
    for i in range(n_parts):
        chunk = reviews[i * size : (i + 1) * size]
        with open(PARTS_DIR / f"part-{i + 1}.jsonl", "w", encoding="utf-8") as f:
            for row in chunk:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"part {i + 1}: {len(chunk)} reviews")


def run_part(part: int) -> None:
    path = PARTS_DIR / f"part-{part}.jsonl"
    if not path.exists():
        sys.exit(f"no {path}. Run `split` first.")
    config = load_config(CONFIG_PATH)
    config["reviews_path"] = str(path)
    config["run_prefix"] = f"qwen-silver-part{part}"
    print(run(config, config_path=CONFIG_PATH, results_root=RESULTS_DIR))


def comparable(meta: dict) -> dict:
    """meta.json without the fields that are allowed to differ between parts."""
    out = {k: v for k, v in meta.items() if k not in PER_PART}
    out["config"] = {k: v for k, v in meta["config"].items() if k not in PER_PART_CONFIG}
    return out


def merge() -> None:
    parts = part_paths()
    if not parts:
        sys.exit("no parts. Run `split` first.")
    run_dirs = []
    for i, path in enumerate(parts, start=1):
        run_dir = latest_run(i)
        if run_dir is None:
            sys.exit(f"part {i} has not been run yet.")
        results = store.RunStore(RESULTS_DIR, run_dir.name).load_results()
        done = [r.review_id for r in results]
        if sorted(done) != sorted(read_ids(path)):
            sys.exit(f"part {i} ({run_dir.name}) is not complete: {len(done)} of {len(read_ids(path))}. Run it again.")
        errors = sum(r.error is not None for r in results)
        if errors == len(results):
            sys.exit(f"every review in part {i} ({run_dir.name}) has an error. Was Ollama running? Run it again.")
        print(f"part {i}: {run_dir.name}, {len(results)} reviews, {errors} errors")
        run_dirs.append(run_dir)

    metas = [json.loads((d / store.META_FILENAME).read_text(encoding="utf-8")) for d in run_dirs]
    for d, meta in zip(run_dirs[1:], metas[1:]):
        if comparable(meta) != comparable(metas[0]):
            sys.exit(f"{d.name} was not run like {run_dirs[0].name} (code, prompt, model or guard differ).")
    if metas[0]["git_dirty"]:
        print("warning: the parts were run with uncommitted changes")

    run_id = store.new_run_id("qwen-silver")
    config = dict(metas[0]["config"], reviews_path="silver outside gold, merged from " + ", ".join(d.name for d in run_dirs))
    config["run_prefix"] = "qwen-silver"
    meta = replace(store.RunMeta.from_dict(metas[0]), run_id=run_id, config=config)
    merged = store.RunStore(RESULTS_DIR, run_id)
    merged.create(meta)
    results = [r for d in run_dirs for r in store.RunStore(RESULTS_DIR, d.name).load_results()]
    merged.write_results(results)
    with open(merged.dir / store.ACTION_LOG_FILENAME, "w", encoding="utf-8") as out:
        for d in run_dirs:
            log = d / store.ACTION_LOG_FILENAME
            if log.exists():
                out.write(log.read_text(encoding="utf-8"))
    print(f"{len(results)} reviews from {len(run_dirs)} parts")
    print(merged.dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent over the silver reviews outside gold, in parts.")
    sub = parser.add_subparsers(dest="command", required=True)
    split_parser = sub.add_parser("split", help="write the reviews into part files")
    split_parser.add_argument("--parts", type=int, default=4)
    run_parser = sub.add_parser("run", help="run one part")
    run_parser.add_argument("part", type=int)
    sub.add_parser("merge", help="join the finished parts into one run")
    args = parser.parse_args()

    if args.command == "split":
        split(args.parts)
    elif args.command == "run":
        run_part(args.part)
    else:
        merge()


if __name__ == "__main__":
    main()
