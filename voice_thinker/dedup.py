"""Exact and near-duplicate removal of dialogues: MinHash over word 5-grams with LSH banding, then an exact Jaccard
check. Eval splits win: a train dialogue near any eval dialogue is dropped, as is a later duplicate within a split."""

from __future__ import annotations

import hashlib
import re

from .schema import Dialogue

NGRAM, PERMS, BANDS, THRESHOLD = 5, 64, 16, 0.8
_ROWS = PERMS // BANDS


def _norm_words(d: Dialogue) -> list[str]:
    text = " ".join(f"{t.text} {t.reply}" for t in d.turns).lower()
    return re.findall(r"[a-z0-9']+", text)


def shingles(d: Dialogue) -> frozenset:
    w = _norm_words(d)
    if len(w) < NGRAM:
        return frozenset([" ".join(w)])
    return frozenset(" ".join(w[i : i + NGRAM]) for i in range(len(w) - NGRAM + 1))


def _h(s: str, salt: int) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8, salt=salt.to_bytes(16, "little")).digest(), "big")


def signature(sh: frozenset) -> tuple:
    return tuple(min(_h(s, p) for s in sh) for p in range(PERMS))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(len(a | b), 1)


class Index:
    """Keeps accepted dialogues; `near(sh)` returns the id of an accepted near-duplicate or None."""

    def __init__(self):
        self.buckets: dict = {}
        self.sets: dict = {}

    def near(self, sh: frozenset) -> str | None:
        sig = signature(sh)
        seen = set()
        for b in range(BANDS):
            for other in self.buckets.get((b, sig[b * _ROWS : (b + 1) * _ROWS]), ()):
                if other not in seen:
                    seen.add(other)
                    if jaccard(sh, self.sets[other]) >= THRESHOLD:
                        return other
        return None

    def add(self, key: str, sh: frozenset) -> None:
        sig = signature(sh)
        self.sets[key] = sh
        for b in range(BANDS):
            self.buckets.setdefault((b, sig[b * _ROWS : (b + 1) * _ROWS]), []).append(key)


def dedup(splits: dict) -> tuple[dict, list]:
    """splits: {name: [Dialogue]}, eval splits first in priority, "train" last. Returns ({name: kept}, dropped),
    dropped as (split, dialogue id, duplicate of)."""
    order = [s for s in splits if s != "train"] + (["train"] if "train" in splits else [])
    idx, kept, dropped = Index(), {}, []
    for name in order:
        kept[name] = []
        for d in splits[name]:
            sh = shingles(d)
            dup = idx.near(sh)
            if dup is not None:
                dropped.append((name, d.id, dup))
                continue
            idx.add(f"{name}:{d.id}", sh)
            kept[name].append(d)
    return kept, dropped
