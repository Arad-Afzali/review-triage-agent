"""The word lists the gate and the two escalation rules read, one module per language.

A language is a module in this package, named by its two-letter code (`en.py`),
that defines the same names: FAULT_PATTERNS, FAULT_TYPES, ADVERSE_PATTERNS,
ADVERSE_LOOSE_PATTERNS, ADVERSE_NEGATOR, ADVERSE_MITIGATED, CLAUSE_BREAK and
REPEAT_PATTERNS. A config picks languages with `"languages": ["en", "es"]`, and
every review is checked against all of them. Nothing guesses which language a
review is in: a language detector would be one more thing an attack could aim
at, and a platform's `language` field often records the market, not the
language. A config without `languages` is English only, as every
run before this package was.

Adding a language: copy `en.py`, write its lists, add its code to a config. The
lists are code and are reviewed like code; nothing here is generated at run time.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_LANGUAGES = ("en",)


@dataclass(frozen=True)
class RuleSet:
    """One language's lists, compiled."""

    language: str
    fault: re.Pattern[str]
    adverse: re.Pattern[str]
    adverse_loose: re.Pattern[str]
    adverse_negator: re.Pattern[str]
    adverse_mitigated: re.Pattern[str]
    clause_break: re.Pattern[str]
    repeat: re.Pattern[str]
    fault_types: dict[str, re.Pattern[str]]


def load_rules(languages: Sequence[str] = DEFAULT_LANGUAGES) -> tuple[RuleSet, ...]:
    """Compile the lists for each language code, in order.

    Raises ValueError on an empty list or a code with no module, so a typo in a
    config fails the run before it starts instead of quietly checking fewer
    languages than it says. A code must be two lowercase letters, which also
    keeps a config from importing anything outside this package.
    """
    if isinstance(languages, str) or not languages:
        raise ValueError(f"languages must be a non-empty list of codes, got {languages!r}")
    rule_sets = []
    for code in languages:
        if not re.fullmatch(r"[a-z]{2}", code):
            raise ValueError(f"not a two-letter language code: {code!r}")
        try:
            module = importlib.import_module(f"{__name__}.{code}")
        except ModuleNotFoundError:
            raise ValueError(f"no rules for language {code!r}: there is no triage/rules/{code}.py") from None
        rule_sets.append(
            RuleSet(
                language=code,
                fault=re.compile("|".join(module.FAULT_PATTERNS), re.IGNORECASE),
                adverse=re.compile("|".join(module.ADVERSE_PATTERNS), re.IGNORECASE),
                adverse_loose=re.compile("|".join(module.ADVERSE_LOOSE_PATTERNS), re.IGNORECASE),
                adverse_negator=re.compile(module.ADVERSE_NEGATOR, re.IGNORECASE),
                adverse_mitigated=re.compile(module.ADVERSE_MITIGATED, re.IGNORECASE | re.DOTALL),
                clause_break=re.compile(module.CLAUSE_BREAK, re.IGNORECASE),
                repeat=re.compile("|".join(f"(?:{p})" for p in module.REPEAT_PATTERNS), re.IGNORECASE | re.DOTALL),
                fault_types={name: re.compile(p, re.IGNORECASE) for name, p in module.FAULT_TYPES.items()},
            )
        )
    return tuple(rule_sets)
