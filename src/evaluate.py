"""Answer correctness and retrieval-gain labels.

All string comparison goes through the single shared normaliser in src/loaders.py.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache

try:
    from src.loaders import normalize_answer  # THE shared normaliser (owner: data-engineer)
    NORMALIZER_IS_FALLBACK = False
except ImportError:  # TODO(analyst): remove once src/loaders.py lands; fallback follows INTERFACES.md contract only.
    NORMALIZER_IS_FALLBACK = True
    _ARTICLES = re.compile(r"\b(a|an|the)\b")

    def normalize_answer(s: str) -> str:
        s = unicodedata.normalize("NFC", s or "").lower()
        s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
        s = _ARTICLES.sub(" ", s)
        return " ".join(s.split())

CLASSES = ("helps", "hurts", "wasted", "useless")

# ------------------------------------------------------------------ script-robust matching (DECISIONS.md #5)
# Models often answer Indic questions in Latin script ("Agra" for gold "आगरा"). With SCRIPT_ROBUST on, a
# prediction also counts as correct if it matches a gold answer after both are mapped to a loose Latin
# phonetic key (Indic -> ITRANS romanisation, then folding of aspiration, voicing, vowels and gemination).
# With ACCEPT_EN_ALIASES on, the item's `answers_en` (data/processed, parallel subset) are accepted as gold too.
# Every score is max(strict, robust): robust matching can only add matches, never remove them.
OPTIONS = {"script_robust": True, "accept_en_aliases": True}
MIN_KEY_LEN = 2  # robust keys shorter than this fall back to strict matching (too ambiguous)


def configure(script_robust: bool | None = None, accept_en_aliases: bool | None = None) -> dict:
    if script_robust is not None:
        OPTIONS["script_robust"] = bool(script_robust)
    if accept_en_aliases is not None:
        OPTIONS["accept_en_aliases"] = bool(accept_en_aliases)
    _key.cache_clear()
    return dict(OPTIONS)


_BLOCKS = [(0x0900, 0x097F, "DEVANAGARI"), (0x0980, 0x09FF, "BENGALI"), (0x0A00, 0x0A7F, "GURMUKHI"),
           (0x0A80, 0x0AFF, "GUJARATI"), (0x0B00, 0x0B7F, "ORIYA"), (0x0B80, 0x0BFF, "TAMIL"),
           (0x0C00, 0x0C7F, "TELUGU"), (0x0C80, 0x0CFF, "KANNADA"), (0x0D00, 0x0D7F, "MALAYALAM")]


def _block(ch: str) -> str | None:
    o = ord(ch)
    for lo, hi, name in _BLOCKS:
        if lo <= o <= hi:
            return name
    return None


def script_of(s: str) -> str:
    """'latin' | 'native' (Indic) | 'mixed' | 'other' (e.g. CJK) | 'none' (no letters: numbers, empty),
    by majority of letters (>= 80%)."""
    lat = ind = oth = 0
    for ch in s or "":
        if unicodedata.category(ch)[0] != "L" or unicodedata.category(ch) == "Lm":
            continue  # marks (Indic vowel signs, combining accents) and digits are not counted
        if ord(ch) < 0x0250:
            lat += 1
        elif _block(ch) is not None:
            ind += 1
        else:
            oth += 1
    tot = lat + ind + oth
    if tot == 0:
        return "none"
    for name, v in (("latin", lat), ("native", ind), ("other", oth)):
        if v >= 0.8 * tot:
            return name
    return "mixed"


def romanize(s: str) -> str:
    """Indic runs -> ITRANS (indic-transliteration); leftovers -> ASCII by NFKD / Unicode letter name."""
    from indic_transliteration import sanscript

    out, run, run_block = [], [], None

    def flush():
        if run:
            r = sanscript.transliterate("".join(run), getattr(sanscript, run_block), sanscript.ITRANS)
            out.append(r.replace("v", "b") if run_block in ("BENGALI", "ORIYA") else r)  # ব/ବ = b
            run.clear()

    for ch in s:
        b = _block(ch)
        if b is not None and (b == run_block or not run):
            run.append(ch); run_block = b
            continue
        flush()
        if b is not None:
            run.append(ch); run_block = b
        else:
            out.append(ch)
    flush()
    res = []
    for ch in unicodedata.normalize("NFKD", "".join(out)):
        if ord(ch) < 128:
            res.append(ch)
        elif unicodedata.category(ch)[0] == "L":  # e.g. Tamil ன ற ழ ள not covered by ITRANS
            name = unicodedata.name(ch, "")
            tail = name.split("LETTER ")[-1].split()[0] if "LETTER " in name else ""
            res.append(tail[:1].lower())
    return "".join(res)


_FOLD = [(r"c(?!h)", "k"),                          # Latin c = k (Calcutta, Cochin); ch = palatal
         (r"(?<=[aeiou])w\b", ""),                     # final -ow/-aw is a vowel (Lucknow)
         (r"([^aeiou\s])h", r"\1"),                    # aspiration / digraphs: kh->k, sh->s, th->t, ch->c
         (r"w", "v"), (r"z", "j"), (r"q", "k"), (r"x", "ks"), (r"f", "p"), (r"y", "i"),
         (r"g", "k"), (r"d", "t"), (r"b", "p"), (r"j", "c"),  # voicing (Tamil script does not mark it)
         (r"\B[aeiou]+", ""),                          # vowels except word-initial (schwa deletion etc.)
         (r"([a-z])\1+", r"\1")]                      # gemination (letters only: keep 100)
_FOLD = [(re.compile(a), b) for a, b in _FOLD]


_NUM = {
    "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
          "seventeen eighteen nineteen twenty",
    "hi": "शून्य एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस",
    "te": "సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది పదకొండు పన్నెండు పదమూడు పద్నాలుగు "
          "పదిహేను పదహారు పదిహేడు పద్దెనిమిది పందొమ్మిది ఇరవై",
    "bn": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চোদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ বিশ",
    "ta": "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து",
}
_TENS = {  # 30..100
    "en": "thirty forty fifty sixty seventy eighty ninety hundred",
    "hi": "तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ",
    "te": "ముప్పై నలభై యాభై అరవై డెబ్బై ఎనభై తొంభై వంద",
    "bn": "ত্রিশ চল্লিশ পঞ্চাশ ষাট সত্তর আশি নব্বই একশো",
    "ta": "முப்பது நாற்பது ஐம்பது அறுபது எழுபது எண்பது தொண்ணூறு நூறு",
}
_NUM_VARIANTS = {"पाँच": 5, "छः": 6, "छे": 6, "पन्द्रह": 15, "ఒక": 1, "ఒకటీ": 1, "నూరు": 100,
                 "চৌদ্দ": 14, "ষোল": 16, "কুড়ি": 20, "শত": 100, "একশ": 100, "ரெண்டு": 2, "twentieth": 20}
_NUM_SUFFIX = ("টি", "টা", "জন", "ों", "ో", "ों")  # classifiers / plural-collective (চারটি, चारों)


def _num_table() -> dict:
    t = {}
    for lang, words in _NUM.items():
        t.update({normalize_answer(w): str(i) for i, w in enumerate(words.split())})
    for lang, words in _TENS.items():
        t.update({normalize_answer(w): str(30 + 10 * i) for i, w in enumerate(words.split())})
    t.update({normalize_answer(w): str(v) for w, v in _NUM_VARIANTS.items()})
    return t


_NUMWORDS = None


def numerals_to_digits(s: str) -> str:
    """Number words (0-20, tens to 100; en/hi/te/bn/ta) -> ASCII digits, token by token. Native digits are
    already mapped to ASCII by normalize_answer."""
    global _NUMWORDS
    if _NUMWORDS is None:
        _NUMWORDS = _num_table()
    out = []
    for tok in normalize_answer(s).split():
        d = _NUMWORDS.get(tok)
        if d is None:
            for suf in _NUM_SUFFIX:
                if tok.endswith(suf) and tok[: -len(suf)] in _NUMWORDS:
                    d = _NUMWORDS[tok[: -len(suf)]]
                    break
        out.append(d if d is not None else tok)
    return " ".join(out)


@lru_cache(maxsize=200_000)
def _key(s: str) -> str:
    k = re.sub(r"[^a-z0-9\s]", "", romanize(numerals_to_digits(s)).lower())
    for rx, rep in _FOLD:
        k = rx.sub(rep, k)
    return " ".join(k.split())


def phonetic_key(s: str) -> str:
    """Loose script-independent key: 'Agra' and 'आगरा' -> 'akr'."""
    return _key(s or "")


def _strict_tokens(s: str) -> list[str]:
    return normalize_answer(s).split()


def _f1(p: list[str], gt: list[str]) -> float:
    if not p or not gt:
        return float(p == gt)
    common = sum((Counter(p) & Counter(gt)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def _variants(pred: str, golds: list[str], robust: bool):
    """(pred_string, gold_strings) pairs to compare: strict, then (if on) phonetic keys."""
    yield normalize_answer(pred), [normalize_answer(g) for g in golds or []]
    if robust:
        yield phonetic_key(pred), [k for k in (phonetic_key(g) for g in golds or [])
                                   if len(k.replace(" ", "")) >= MIN_KEY_LEN or (k and k.replace(" ", "").isdigit())]


def _robust(robust):
    return OPTIONS["script_robust"] if robust is None else robust


def token_f1(pred: str, golds: list[str], robust: bool | None = None) -> float:
    """Max SQuAD-style token F1 over gold answers (max over strict / script-robust keys)."""
    return max((_f1(p.split(), g.split()) for p, gs in _variants(pred, golds, _robust(robust)) for g in gs), default=0.0)


def in_accuracy(pred: str, golds: list[str], robust: bool | None = None) -> int:
    """1 if any normalised gold answer is contained (at token boundaries) in the normalised prediction."""
    return int(any(g and f" {g} " in f" {p} " for p, gs in _variants(pred, golds, _robust(robust)) for g in gs))


def exact_match(pred: str, golds: list[str], robust: bool | None = None) -> int:
    return int(any(p == g for p, gs in _variants(pred, golds, _robust(robust)) for g in gs))


def gold_set(row: dict, answers_en: list[str] | None = None, accept_en: bool | None = None) -> list[str]:
    g = list(row.get("answers") or [])
    accept_en = OPTIONS["accept_en_aliases"] if accept_en is None else accept_en
    if accept_en:
        g += [a for a in (answers_en if answers_en is not None else row.get("answers_en") or []) if a not in g]
    return g


def score_row(row: dict, answers_en: list[str] | None = None, robust: bool | None = None,
              accept_en: bool | None = None) -> dict:
    a, g = row.get("answer", ""), gold_set(row, answers_en, accept_en)
    return {"f1": token_f1(a, g, robust), "in_acc": in_accuracy(a, g, robust), "em": exact_match(a, g, robust)}


def score_row_strict(row: dict) -> dict:
    """Contract-strict scoring: `answers` only, shared normaliser only (for the diagnostic)."""
    return score_row(row, answers_en=[], robust=False, accept_en=False)


def gain_label(cb_correct: int, rag_correct: int) -> str:
    """helps: wrong->right, hurts: right->wrong, wasted: right->right, useless: wrong->wrong."""
    if cb_correct:
        return "wasted" if rag_correct else "hurts"
    return "helps" if rag_correct else "useless"


def string_agreement(a: str, b: str, robust: bool | None = None) -> float:
    """Normalised string match in [0,1] (token F1 between two answers; script-robust when enabled, so an
    Indic-script answer and its Latin-script English-question answer can agree)."""
    return token_f1(a, [b], robust)
