"""Spoken-style rules: eight binary checks that a reply can be voiced as is. The score is the share passed."""

from __future__ import annotations

import re
import unicodedata

MAX_WORDS, MAX_SENTENCES, MAX_MEAN_SENTENCE = 40, 3, 18

_MARKUP = re.compile(r"[*#`|_]|^\s*(?:[-•]|\d+[.)])\s", re.M)
_LINK = re.compile(r"https?://|www\.|\b\w+\.(?:com|org|net|io|ai)\b", re.I)
_SYMBOL = re.compile(r"[%&@$€£+=/\\~^{}\[\]<>]")
_BOILERPLATE = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\blanguage model\b|\bi am an ai\b|\bi don'?t have feelings\b",
                          re.I)
_SENTENCE_END = re.compile(r"[.!?]+(?:\s+|$)")


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def _has_emoji(text: str) -> bool:
    return any(unicodedata.category(ch) in ("So", "Cs") for ch in text)


RULES = {
    "no_markup": lambda t: "\n" not in t.strip() and not _MARKUP.search(t),
    "no_links_emoji_symbols": lambda t: not (_LINK.search(t) or _SYMBOL.search(t) or _has_emoji(t)),
    "short": lambda t: len(t.split()) <= MAX_WORDS,
    "few_sentences": lambda t: len(_sentences(t)) <= MAX_SENTENCES,
    "short_sentences": lambda t: sum(len(s.split()) for s in _sentences(t)) / max(len(_sentences(t)), 1)
    <= MAX_MEAN_SENTENCE,
    "no_parentheses_semicolons": lambda t: not re.search(r"[();]", t),
    "no_boilerplate": lambda t: not _BOILERPLATE.search(t),
    "numbers_as_words": lambda t: not re.search(r"\d", t),
}


def spoken_failures(text: str) -> list[str]:
    """Names of the rules a non-empty reply fails; an empty reply fails every rule."""
    if not text or not text.strip():
        return list(RULES)
    return [name for name, ok in RULES.items() if not ok(text)]


def spoken_score(text: str) -> float:
    return 1.0 - len(spoken_failures(text)) / len(RULES)
