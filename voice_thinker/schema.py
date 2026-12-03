"""Annotated dialogues as the teacher writes them, parsed and validated.

The teacher writes each user turn as an ASR-style transcript with inline markers between words:

    so i got my results back [CUE:oh wow] and i passed [INFO] all of them but [PIVOT] ...

- [CUE:<filler>]  an emotional or surprising cue lands here; <filler> is a 1-3 word vocal reaction.
- [INFO]          from here on the right reply to the turn is clear.
- [PIVOT]         a late clause starts that changes the right reply (pivot turns only).
- [PREINFO]       the reply that fits the turn up to [PIVOT] is clear from here (pivot turns only, before [PIVOT]).

Markers are positions, not words: a marker's position is the number of words before it. Markers keep the annotation
exact where a model asked for word indices would miscount.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .spoken import spoken_failures

_MARK = re.compile(r"\[(CUE:[^\]]*|INFO|PIVOT|PREINFO)\]")
MIN_WORDS, MAX_WORDS, MAX_REPLY_WORDS = 6, 80, 40


@dataclass(frozen=True)
class UserTurn:
    text: str
    info: int
    reply: str
    cues: tuple = ()                    # ((position, filler), ...)
    pivot: int | None = None
    pre_info: int | None = None
    pre_pivot_reply: str | None = None

    @property
    def words(self) -> list[str]:
        return self.text.split()

    @property
    def is_pivot(self) -> bool:
        return self.pivot is not None


@dataclass
class Dialogue:
    id: str
    split: str
    seed_source: str
    seed_id: str
    teacher: str
    turns: list = field(default_factory=list)   # [UserTurn]; the agent's reply to turn i is turns[i].reply

    def to_json(self) -> dict:
        d = asdict(self)
        d["turns"] = [dict(asdict(t), cues=[list(c) for c in t.cues]) for t in self.turns]
        return d

    @classmethod
    def from_json(cls, d: dict) -> Dialogue:
        turns = [UserTurn(**dict(t, cues=tuple(tuple(c) for c in t["cues"]))) for t in d["turns"]]
        return cls(**dict(d, turns=turns))


def parse_marked(marked: str) -> tuple[str, dict]:
    """(clean text, {"cues": [(pos, filler)], "INFO": [pos], "PIVOT": [pos], "PREINFO": [pos]})."""
    words: list[str] = []
    marks: dict = {"cues": [], "INFO": [], "PIVOT": [], "PREINFO": []}
    pos = 0
    for i, chunk in enumerate(_MARK.split(marked)):
        if i % 2:                                  # re.split puts each captured marker at an odd index
            if chunk.startswith("CUE:"):
                marks["cues"].append((pos, " ".join(chunk[4:].split())))
            else:
                marks[chunk].append(pos)
            continue
        new = chunk.split()
        words += new
        pos += len(new)
    return " ".join(words), marks


def turn_from_teacher(raw: dict) -> tuple[UserTurn | None, list[str]]:
    """A teacher turn {"user": marked text, "reply": str, "pre_pivot_reply": str | null} → (turn, problems)."""
    problems: list[str] = []
    marked, reply = raw.get("user"), raw.get("reply")
    if not isinstance(marked, str) or not isinstance(reply, str):
        return None, ["user and reply must be strings"]
    if re.search(r"\[[^\]]*\]", _MARK.sub("", marked)):
        problems.append("unknown marker")
    text, m = parse_marked(marked)
    n = len(text.split())
    if not MIN_WORDS <= n <= MAX_WORDS:
        problems.append(f"{n} words, outside [{MIN_WORDS}, {MAX_WORDS}]")
    if len(m["INFO"]) != 1:
        problems.append(f"{len(m['INFO'])} [INFO] markers, need 1")
    info = m["INFO"][0] if m["INFO"] else 0
    if not 1 <= info <= n:
        problems.append("[INFO] outside the turn")
    for pos, filler in m["cues"]:
        if not 1 <= pos <= n or not 1 <= len(filler.split()) <= 3 or re.search(r"[<>\[\]]", filler):
            problems.append(f"bad cue at {pos}: {filler!r}")
    pre = raw.get("pre_pivot_reply")
    pivot = pre_info = None
    if m["PIVOT"] or m["PREINFO"] or pre:
        if len(m["PIVOT"]) != 1 or len(m["PREINFO"]) != 1 or not isinstance(pre, str) or not pre.strip():
            problems.append("a pivot turn needs one [PIVOT], one [PREINFO] and a pre_pivot_reply")
        else:
            pivot, pre_info = m["PIVOT"][0], m["PREINFO"][0]
            if not 1 <= pre_info <= pivot < info <= n or pivot > n - 2:
                problems.append("need 1 <= [PREINFO] <= [PIVOT] < [INFO] <= words, with a late clause after [PIVOT]")
    for name, r in (("reply", reply), ("pre_pivot_reply", pre if pivot is not None else None)):
        if r is None:
            continue
        if len(r.split()) > MAX_REPLY_WORDS:
            problems.append(f"{name} over {MAX_REPLY_WORDS} words")
        problems += [f"{name}: {f}" for f in spoken_failures(r)]
        if re.search(r"[<>\[\]]", r):
            problems.append(f"{name} contains brackets")
    if problems:
        return None, problems
    return UserTurn(text=text, info=info, reply=" ".join(reply.split()), cues=tuple(m["cues"]), pivot=pivot,
                    pre_info=pre_info, pre_pivot_reply=" ".join(pre.split()) if pivot is not None else None), []
