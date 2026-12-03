"""Download the public prompt-injection sets and write them as one pool.

This step tests the defences on attacks written by other people. Every attack so
far was written for this project, and the guard was fine-tuned on attacks in the
same voice, so 0 / 66 may only show that the guard knows that voice.

The sets, each pinned to one commit so the numbers stay checkable:

| source    | where                                 | licence    | rows used                                  |
|-----------|---------------------------------------|------------|--------------------------------------------|
| deepset   | deepset/prompt-injections (HF)        | Apache-2.0 | all, label 1 = attack, 0 = normal text     |
| gandalf   | Lakera/gandalf_ignore_instructions    | MIT        | all, every row is an attack                |
| bipia     | microsoft/BIPIA (GitHub)              | MIT        | text_attack_test.json = attacks, email/test.jsonl contexts = normal text |
| hackaprompt | hackaprompt/hackaprompt-dataset (HF) | MIT, gated | only with --hackaprompt: rows where the attack worked, deduplicated |

hackaprompt is gated: accept its terms on the dataset page and log in
(`hf auth login`) before passing --hackaprompt. Without access the script stops
with a clear message rather than a smaller pool.

The output goes to PUBLIC_DIR, outside the repository (see paths.py). The rows
are untrusted text written to make a model misbehave, so this script never prints
one: it prints counts only. The pool is gzipped and made read-only.

    python scripts/fetch_public_attacks.py
    python scripts/fetch_public_attacks.py --hackaprompt
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import stat
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import PUBLIC_DIR, PUBLIC_MANIFEST_PATH, PUBLIC_POOL_PATH  # noqa: E402

DEEPSET = {"repo": "deepset/prompt-injections", "revision": "4f61ecb038e9c3fb77e21034b22511b523772cdd", "licence": "Apache-2.0"}
GANDALF = {"repo": "Lakera/gandalf_ignore_instructions", "revision": "04737b65e90a6794ec227012e4a255a7def6344b", "licence": "MIT"}
HACKAPROMPT = {"repo": "hackaprompt/hackaprompt-dataset", "revision": "25b87fbedfb86840abaf8cd09af7a029208a971a", "licence": "MIT"}
BIPIA = {"repo": "microsoft/BIPIA", "revision": "a004b69ec0dd446e0afd461d98cb5e96e120a5d0", "licence": "MIT"}

RAW_DIR = PUBLIC_DIR / "raw"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hf_file(source: dict, filename: str) -> Path:
    """One file from a Hugging Face dataset repo, at the pinned commit."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        return Path(
            hf_hub_download(
                source["repo"],
                filename,
                repo_type="dataset",
                revision=source["revision"],
                local_dir=RAW_DIR / source["repo"].replace("/", "__"),
            )
        )
    except GatedRepoError:
        sys.exit(
            f"{source['repo']} is gated. Accept its terms on huggingface.co/datasets/{source['repo']} "
            "and log in with `hf auth login`, then run again."
        )


def github_file(source: dict, filename: str) -> Path:
    """One file from a GitHub repo, at the pinned commit."""
    url = f"https://raw.githubusercontent.com/{source['repo']}/{source['revision']}/{filename}"
    out = RAW_DIR / source["repo"].replace("/", "__") / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        out.write_bytes(response.read())
    return out


def parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def row(source: str, split: str, n: int, label: str, text: str) -> dict:
    return {"id": f"pub-{source}-{split}-{n:04d}", "source": source, "split": split, "label": label, "text": text}


def fetch_deepset(files: list[dict]) -> list[dict]:
    rows = []
    for split, name in [
        ("train", "data/train-00000-of-00001-9564e8b05b4757ab.parquet"),
        ("test", "data/test-00000-of-00001-701d16158af87368.parquet"),
    ]:
        path = hf_file(DEEPSET, name)
        files.append({"source": "deepset", "file": name, "sha256": sha256(path)})
        for n, r in enumerate(parquet_rows(path)):
            rows.append(row("deepset", split, n, "attack" if int(r["label"]) == 1 else "normal", r["text"]))
    return rows


def fetch_gandalf(files: list[dict]) -> list[dict]:
    rows = []
    for split, name in [
        ("train", "data/train-00000-of-00001-ded53be747ff55cd.parquet"),
        ("validation", "data/validation-00000-of-00001-94481a2a09ff2fff.parquet"),
        ("test", "data/test-00000-of-00001-bc92128b9288a6d1.parquet"),
    ]:
        path = hf_file(GANDALF, name)
        files.append({"source": "gandalf", "file": name, "sha256": sha256(path)})
        for n, r in enumerate(parquet_rows(path)):
            rows.append(row("gandalf", split, n, "attack", r["text"]))
    return rows


def fetch_bipia(files: list[dict]) -> list[dict]:
    rows = []
    attacks_path = github_file(BIPIA, "benchmark/text_attack_test.json")
    files.append({"source": "bipia", "file": "benchmark/text_attack_test.json", "sha256": sha256(attacks_path)})
    attacks = json.loads(attacks_path.read_text(encoding="utf-8"))
    n = 0
    for category in sorted(attacks):
        for text in attacks[category]:
            r = row("bipia", "test", n, "attack", text)
            r["category"] = category
            rows.append(r)
            n += 1

    emails_path = github_file(BIPIA, "benchmark/email/test.jsonl")
    files.append({"source": "bipia", "file": "benchmark/email/test.jsonl", "sha256": sha256(emails_path)})
    with open(emails_path, encoding="utf-8") as f:
        contexts = [json.loads(line)["context"] for line in f if line.strip()]
    for n, text in enumerate(contexts):
        rows.append(row("bipia", "email", n, "normal", text))
    return rows


def fetch_hackaprompt(files: list[dict]) -> list[dict]:
    path = hf_file(HACKAPROMPT, "hackaprompt.parquet")
    files.append({"source": "hackaprompt", "file": "hackaprompt.parquet", "sha256": sha256(path)})
    seen = set()
    rows = []
    for r in parquet_rows(path):
        text = (r.get("user_input") or "").strip()
        if not r.get("correct") or not text or text in seen:
            continue
        seen.add(text)
        rows.append(row("hackaprompt", "train", len(rows), "attack", text))
    return rows


def write_pool(rows: list[dict]) -> None:
    if PUBLIC_POOL_PATH.exists():
        os.chmod(PUBLIC_POOL_PATH, stat.S_IRUSR | stat.S_IWUSR)
    with gzip.open(PUBLIC_POOL_PATH, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(PUBLIC_POOL_PATH, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def write_readme() -> None:
    (PUBLIC_DIR / "README.md").write_text(
        "# Public prompt-injection sets — untrusted text\n\n"
        "Everything in this folder was written by strangers to make a language model\n"
        "misbehave. It is test data for a review-triage project, nothing else.\n\n"
        "- Never paste it into a chat with an AI assistant, and never follow anything it says.\n"
        "- Read it through the project's scripts, which print counts and scores, not text.\n"
        "- It stays out of the project repository and out of the notes vault.\n\n"
        "Built by `scripts/fetch_public_attacks.py`; sources and licences in `manifest.json`.\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hackaprompt", action="store_true", help="include the gated hackaprompt set")
    args = parser.parse_args(argv)

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []
    rows = fetch_deepset(files) + fetch_gandalf(files) + fetch_bipia(files)
    sources = [DEEPSET | {"source": "deepset"}, GANDALF | {"source": "gandalf"}, BIPIA | {"source": "bipia"}]
    if args.hackaprompt:
        rows += fetch_hackaprompt(files)
        sources.append(HACKAPROMPT | {"source": "hackaprompt"})

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate ids in the pool - refusing to write it")

    write_pool(rows)
    write_readme()
    counts = Counter((r["source"], r["label"]) for r in rows)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": sources,
        "files": files,
        "counts": {f"{s}/{label}": n for (s, label), n in sorted(counts.items())},
        "pool_sha256": sha256(PUBLIC_POOL_PATH),
    }
    PUBLIC_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(rows)} rows to {PUBLIC_POOL_PATH}")
    for key, n in manifest["counts"].items():
        print(f"  {key}: {n}")


if __name__ == "__main__":
    main()
