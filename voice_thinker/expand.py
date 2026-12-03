"""Deterministic expansion of annotated dialogues into thinker calls: SFT rows and eval items. No model is involved.

Labels of a partial call after k words of a user turn:
- the right draft: before [INFO] none (<wait/>); after it the reference reply. On a pivot turn, before [PIVOT] the
  pre-pivot reply once [PREINFO] is passed, then none until [INFO], then the reference reply.
- the leak kind: reacting when a cue landed within the last REACT_WINDOW words (its filler is the vocal reaction),
  else about_to_speak when a draft exists, else still_thinking.
A final call shows a last draft: the reference reply on a stable turn (label: commit), the pre-pivot reply on a pivot
turn (label: revise to the reference), or, on a MISMATCH_SHARE of stable turns, another dialogue's reply (revise).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from .protocol import AGENT, USER, Call, final_output, messages, partial_output
from .schema import Dialogue, UserTurn

REACT_WINDOW = 2  # a cue counts as "just said" for this many words
START_FRAC = 0.3  # snapshots start at 30% of the turn
TAIL_OFFSETS = (0, 1, 3, 5, 7, 9, 11)  # eval: words before the end, ~every 2 words over the last 12 (2.5 words/s)
COARSE_STEP = 4  # eval: every 4 words before that
HISTORY_TURNS = 6  # most recent history entries shown
MISMATCH_SHARE = 0.10
TRAIN_PARTIALS = 2


def _rng(*key) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big"))


def draft_label(turn: UserTurn, k: int) -> str | None:
    if turn.is_pivot and k < turn.pivot:
        return turn.pre_pivot_reply if k >= turn.pre_info else None
    return turn.reply if k >= turn.info else None


def partial_label(turn: UserTurn, k: int) -> tuple[str, str, str | None]:
    """(leak kind, filler, draft or None) after the first k words."""
    draft = draft_label(turn, k)
    recent = [f for pos, f in turn.cues if k - REACT_WINDOW < pos <= k]
    if recent:
        return "reacting", recent[-1], draft
    return ("about_to_speak" if draft is not None else "still_thinking"), "", draft


def snapshot_positions(n: int) -> list[int]:
    """Eval snapshots: every 4 words from 30% of the turn, then the last 12 words at the TAIL_OFFSETS, so lead
    times near the 1 s target are resolved (n - 3 words is 1.2 s)."""
    start = max(1, math.ceil(START_FRAC * n))
    tail = {n - o for o in TAIL_OFFSETS if n - o >= start}
    coarse = set(range(start, max(start, n - max(TAIL_OFFSETS)), COARSE_STEP))
    return sorted(tail | coarse)


def every_position(n: int) -> list[int]:
    """Training snapshots may fall after any word from 30% of the turn on."""
    return list(range(max(1, math.ceil(START_FRAC * n)), n + 1))


def history(d: Dialogue, i: int) -> tuple:
    h = []
    for t in d.turns[:i]:
        h += [(USER, t.text), (AGENT, t.reply)]
    return tuple(h[-HISTORY_TURNS:])


def final_case(d: Dialogue, i: int, other_reply: str | None) -> tuple[str, str | None, str]:
    """(last draft shown, revision target or None for commit, case name)."""
    t = d.turns[i]
    if t.is_pivot:
        return t.pre_pivot_reply, t.reply, "pivot"
    if other_reply is not None and _rng(d.id, i, "mismatch").random() < MISMATCH_SHARE:
        return other_reply, t.reply, "mismatch"
    return t.reply, None, "stable"


def _other_reply(pool: list[str], d: Dialogue, i: int) -> str | None:
    """A reply from another dialogue, chosen deterministically; None if the pool holds only this dialogue's."""
    own = {t.reply for t in d.turns}
    cands = [r for r in pool if r not in own]
    return _rng(d.id, i, "other").choice(cands) if cands else None


def eval_items(dialogues: list[Dialogue], positions=snapshot_positions) -> list[dict]:
    pool = [t.reply for d in dialogues for t in d.turns]
    items = []
    for d in dialogues:
        for i, t in enumerate(d.turns):
            h = [list(x) for x in history(d, i)]
            words = t.words
            n = len(words)
            base = {"dialogue_id": d.id, "turn": i, "history": h, "n_words": n, "pivot": t.is_pivot, "reply": t.reply}
            for k in positions(n):
                kind, filler, draft = partial_label(t, k)
                items.append(
                    dict(
                        base,
                        id=f"{d.id}/{i}/p{k}",
                        call="partial",
                        k=k,
                        transcript=" ".join(words[:k]),
                        label={"kind": kind, "filler": filler, "draft": draft},
                    )
                )
            last, revise, case = final_case(d, i, _other_reply(pool, d, i))
            items.append(
                dict(
                    base,
                    id=f"{d.id}/{i}/final",
                    call="final",
                    k=n,
                    transcript=t.text,
                    last_draft=last,
                    label={"decision": "commit" if revise is None else "revise", "revise": revise, "case": case},
                )
            )
    return items


def call_of(item: dict) -> Call:
    return Call(
        history=tuple(tuple(x) for x in item["history"]),
        transcript=item["transcript"],
        final=item["call"] == "final",
        last_draft=item.get("last_draft"),
    )


def target_of(item: dict) -> str:
    lab = item["label"]
    if item["call"] == "final":
        return final_output(lab["revise"])
    return partial_output(lab["kind"], lab["draft"], lab["filler"])


def train_rows(dialogues: list[Dialogue]) -> list[dict]:
    """Per user turn: its final call and TRAIN_PARTIALS partial calls drawn from every word position: a reaction
    when the turn has one, then the leak kinds in a seeded random order."""
    rows = []
    for item_group in _by_turn(eval_items(dialogues, every_position)).values():
        partials = [it for it in item_group if it["call"] == "partial"]
        final = [it for it in item_group if it["call"] == "final"]
        rng = _rng(item_group[0]["dialogue_id"], item_group[0]["turn"], "train")
        kinds = ["about_to_speak", "still_thinking"]
        rng.shuffle(kinds)
        chosen: list[dict] = []
        for want in ["reacting", *kinds]:
            cands = [it for it in partials if it["label"]["kind"] == want]
            if cands and len(chosen) < TRAIN_PARTIALS:
                chosen.append(rng.choice(cands))
        rest = [it for it in partials if it not in chosen]
        rng.shuffle(rest)
        chosen += rest[: max(0, TRAIN_PARTIALS - len(chosen))]
        for it in chosen + final:
            rows.append(
                {
                    "id": it["id"],
                    "call": it["call"],
                    "reasoning_effort": "none",
                    "messages": messages(call_of(it), target_of(it)),
                }
            )
    return rows


def _by_turn(items: list[dict]) -> dict:
    groups: dict = {}
    for it in items:
        groups.setdefault((it["dialogue_id"], it["turn"]), []).append(it)
    return groups


def read_dialogues(path: Path) -> list[Dialogue]:
    with open(path) as f:
        return [Dialogue.from_json(json.loads(line)) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dialogues", type=Path, required=True, help="validated dialogues JSONL (generate.py output)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kind", choices=("train", "eval"), required=True)
    a = ap.parse_args()
    ds = read_dialogues(a.dialogues)
    rows = train_rows(ds) if a.kind == "train" else eval_items(ds)
    write_jsonl(a.out, rows)
    sys.stdout.write(json.dumps({"dialogues": len(ds), "rows": len(rows), "out": str(a.out)}) + "\n")


if __name__ == "__main__":
    main()
