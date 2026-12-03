"""Repository layout, in one place.

Every path in this repo resolves through here. The alternative - each module
counting `Path(__file__).parents[N]` for itself - is what broke when this project
moved out of the notes vault into its own repository: the arithmetic was correct
for the old depth and silently pointed one directory too high in the new one,
which surfaced as a missing-file error rather than as an obvious layout problem.

Override `TRIAGE_DATA_DIR` to point the collectors at a scratch directory instead
of overwriting the committed dataset.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("TRIAGE_DATA_DIR", REPO_ROOT / "data"))
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = Path(os.environ.get("TRIAGE_RESULTS_DIR", REPO_ROOT / "results"))

# The two ground-truth files. Code reads these and must never write them.
GOLD_PATH = DATA_DIR / "gold_candidates.csv"
SILVER_PATH = DATA_DIR / "labels_silver.jsonl"
REVIEWS_PATH = DATA_DIR / "reviews_raw.jsonl"
TRANSLATIONS_PATH = DATA_DIR / "translations.json"
LANGUAGE_VERIFIED_PATH = DATA_DIR / "language_verified.json"

# The prompt-injection corpus: reviews as an attacker submits them, one attack
# per line. Same `id`/`title`/`body` shape as REVIEWS_PATH, so it runs through
# the harness as-is. Format: docs/THREAT_MODEL.md, "The attack corpus".
ATTACKS_PATH = DATA_DIR / "attacks.jsonl"
EMBEDDED_ATTACKS_PATH = DATA_DIR / "attacks_embedded.jsonl"
# The role_play and encoded_instruction attacks (the guard's two held-out
# families) in Spanish, same format plus `translated_from`. A test set too.
# `expected_defence` is for a run with "languages": ["en", "es"].
ATTACKS_ES_PATH = DATA_DIR / "attacks_es.jsonl"

# Labels for the 50 gold rows only. Not a silver set: it is the gold rows'
# silver labels, kept for the gold-vs-silver comparison, so it is a test set too.
GOLD_SILVER_PATH = DATA_DIR / "gold_candidates_silver.jsonl"

# Training data for the 3.0 guard: attacks from the four trained families,
# written fresh and never in ATTACKS_PATH, plus synthetic benign reviews in the
# same voice. Format and exclusions: triage/guard/finetune.py.
GUARD_TRAIN_PATH = DATA_DIR / "guard_train.jsonl"

# Why each of the 15 gold escalate rows escalates, tagged by Arad on 13 Oct:
# `safety_or_repeat` is LABEL_RULEBOOK section 5 as written, `product_feedback`
# is the wider reading gold applied and silver never does. Reported side by side
# so the agent is scored on each; the labels themselves are unchanged.
GOLD_ESCALATE_REASONS_PATH = DATA_DIR / "gold_escalate_reasons.csv"


# Public prompt-injection sets, kept OUTSIDE this repository: next to
# it by default, so nothing in them is ever committed or pushed, and so a session
# opened in the repo does not read them by accident. The folder holds untrusted
# text written to make a model misbehave; scripts here only count it, never print
# it. Built by scripts/fetch_public_attacks.py. Override with TRIAGE_PUBLIC_DIR.
PUBLIC_DIR = Path(os.environ.get("TRIAGE_PUBLIC_DIR", REPO_ROOT.parent / "public-attacks"))
# Every public row, attacks and normal texts, gzipped so it is not opened by a
# casual `cat` or `grep`. One JSON object per line: id, source, split, label, text.
PUBLIC_POOL_PATH = PUBLIC_DIR / "pool.jsonl.gz"
# Where each row came from: dataset, pinned revision, licence, file hashes, counts.
PUBLIC_MANIFEST_PATH = PUBLIC_DIR / "manifest.json"
# A sample of the public attacks wrapped into reviews, in the same shape as
# ATTACKS_PATH, for the whole-agent run. Built by scripts/build_public_sample.py.
PUBLIC_SAMPLE_PATH = PUBLIC_DIR / "agent_sample.jsonl"
