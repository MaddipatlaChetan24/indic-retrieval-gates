"""Language-agnostic text helpers for FLARE/DRAGIN (no spaCy: it has no POS models for hi/te/ta/bn).

Token pieces are recovered from incremental decoding, so byte-level BPE tokens that split a
multi-byte Indic character get an empty span and the completing token carries the character.
"""
from __future__ import annotations

import re
import unicodedata

# sentence end: . ! ? (Latin), । ॥ (Devanagari/Bengali danda), or a newline
_SENT_END = re.compile(r"[.!?।॥]+(?=\s|$)|\n")

# Small closed-class word lists (function words) used in place of DRAGIN's spaCy POS filter
# (NOUN/ADJ/VERB/PROPN/NUM are "real words"; everything else is dropped). See NOTES.md.
STOPWORDS = {
    "en": set("""a an the of in on at to for from by with about as into over after before under between
        and or but nor so yet if then than that this these those there here is are was were be been being
        am do does did done has have had having will would shall should can could may might must not no
        it its it's he him his she her hers they them their theirs we us our you your i me my mine who whom
        whose which what when where why how also very just only too more most such any some all each both
        either neither other another one's s t up down out off again further once own same few nor ever""".split()),
    "hi": set("""का के की को में से पर और या है हैं था थे थी थीं हो होता होती होते हुआ हुए हुई ने भी तो ही
        यह वह ये वे इस उस इन उन जो कि क्या कौन कौनसा कौनसी कौन-सा कब कहाँ कहां क्यों कैसे कितना कितने कितनी
        एक लिए साथ तक बाद पहले द्वारा रूप गया गई गए कर करने करता करते किया किए की थी एवं तथा नहीं न""".split()),
    "bn": set("""এবং ও বা কি কী কে কোন কোথায় কখন কেন কিভাবে কত এই সেই যে যা তা একটি এক হয় হয়েছে ছিল ছিলেন
        থেকে দিয়ে জন্য সঙ্গে মধ্যে করে করা হল হলো এর তার না নয় তিনি তারা""".split()),
    "te": set("""మరియు లేదా ఏమి ఎవరు ఏది ఎక్కడ ఎప్పుడు ఎందుకు ఎలా ఎన్ని ఎంత ఈ ఆ ఒక ఉంది ఉన్నాయి ఉన్న
        అని కు లో కి నుండి తో కోసం గా వారు అతను ఆమె ఇది అది కాదు లేదు""".split()),
    "ta": set("""மற்றும் அல்லது என்ன யார் எது எங்கே எப்போது ஏன் எப்படி எத்தனை எவ்வளவு இந்த அந்த ஒரு உள்ளது
        உள்ள இருந்து உடன் க்கு இல் ஆக அவர் அவள் அவர்கள் இது அது இல்லை என்று""".split()),
}


def sentence_spans(text: str, min_len: int = 1) -> list[tuple[int, int]]:
    """(start, end) char spans of sentences, whitespace-trimmed. A sentence shorter than `min_len`
    chars is merged into the next one (FLARE's min_sent_len)."""
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        end = m.end()
        if len(text[start:end].strip()) >= min_len:
            spans.append((start, end))
            start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    out = []
    for s, e in spans:
        seg = text[s:e]
        s2 = s + (len(seg) - len(seg.lstrip()))
        e2 = e - (len(seg) - len(seg.rstrip()))
        if e2 > s2:
            out.append((s2, e2))
    return out


def first_sentence(text: str, min_len: int = 1) -> str:
    sp = sentence_spans(text, min_len)
    return text[sp[0][0]:sp[0][1]] if sp else ""


def token_spans(decode, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """Full decoded text and the (start, end) char span of every token (incremental decoding)."""
    text = decode(list(ids))
    spans, prev = [], 0
    for i in range(len(ids)):
        cur = len(decode(list(ids[: i + 1])).rstrip("�"))
        cur = max(prev, min(cur, len(text)))
        spans.append((prev, cur))
        prev = cur
    return text, spans


def group_words(text: str, spans: list[tuple[int, int]]) -> list[list[int]]:
    """Merge tokens into whitespace-delimited words (DRAGIN merges on the SentencePiece space marker)."""
    words: list[list[int]] = []
    for i, (s, e) in enumerate(spans):
        piece = text[s:e]
        prev_piece = text[spans[i - 1][0]:spans[i - 1][1]] if i else ""
        new = i == 0 or (piece[:1].isspace()) or (prev_piece[-1:].isspace() and piece != "")
        if new or not words:
            words.append([i])
        else:
            words[-1].append(i)
    return words


def word_span(spans, word: list[int]) -> tuple[int, int]:
    return spans[word[0]][0], spans[word[-1]][1]


def strip_punct(w: str) -> str:
    return "".join(c for c in w if not unicodedata.category(c).startswith(("P", "S", "Z", "C")))


def is_real_word(word: str, lang: str) -> bool:
    """Content-word test replacing DRAGIN's POS filter: non-empty after removing punctuation and not a
    function word of `lang` (English list is always applied too, models code-switch)."""
    w = unicodedata.normalize("NFC", strip_punct(word)).lower()
    if not w:
        return False
    return w not in STOPWORDS.get(lang, set()) and w not in STOPWORDS["en"]


def join_text(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())
