"""Data loading and THE shared answer normaliser (owner: data-engineer).

Every evaluator must import `normalize_answer` from here; do not re-implement it.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
LANGS = ("en", "hi", "te", "ta", "bn")

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_EN_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    """NFC, drop zero-width chars, lowercase, any Unicode decimal digit -> ASCII,
    punctuation (Unicode category P*) and symbols (S*) -> space, English articles removed,
    whitespace collapsed. Combining marks (Indic vowel signs, viramas) are kept."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s)).translate(_ZERO_WIDTH).lower()
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        elif cat[0] in "PS":
            out.append(" ")
        else:
            out.append(ch)
    s = _EN_ARTICLES.sub(" ", "".join(out))
    return " ".join(s.split())


def _read(lang: str) -> list[dict]:
    path = PROCESSED / f"{lang}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_lang(lang: str, split: str | None = None, subset: str | None = None,
              n: int | None = None, seed: int = 13) -> list[dict]:
    """Rows of data/processed/{lang}.jsonl in file order (deterministic).

    split: train|cal|test|None(all); subset: native|parallel|None(all).
    n: fixed sample of n rows stratified by (subset, split) with proportional
    (largest-remainder) allocation; same seed -> same rows. Returned in file order.
    """
    rows = [r for r in _read(lang)
            if (split in (None, "all") or r["split"] == split)
            and (subset in (None, "all") or r["subset"] == subset)]
    if n is None or n >= len(rows):
        return rows
    strata: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        strata.setdefault((r["subset"], r["split"]), []).append(i)
    keys = sorted(strata)
    quotas = {k: n * len(strata[k]) / len(rows) for k in keys}
    alloc = {k: int(quotas[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(quotas[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(seed)
    keep: list[int] = []
    for k in keys:
        keep += rng.sample(strata[k], alloc[k])
    return [rows[i] for i in sorted(keep)]
