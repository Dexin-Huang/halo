"""The check pass: a second model call per dialogue that audits the teacher's markers, then fixes or rejects.

    python -m voice_thinker.verify --input data/dialogues/train.jsonl --out data/checked/train.jsonl \
        --provider openrouter --model openai/gpt-oss-120b --budget-usd 2

For every user turn the checker sees the words heard up to [INFO], the rest of the turn and the reply, and answers
whether the reply could already be given from the heard words alone (A). For a pivot turn it also answers whether
the pre-pivot reply fits the words before the late clause and the late clause makes it wrong (B).
- A is false: [INFO] moves to the end of the turn (the reply is only clear once the user has finished). The label
  stays truthful; the turn just offers no early draft.
- B is false: the turn loses its pivot (no pre-pivot reply, a commit label), since the late clause does not
  change the right reply; its [INFO] still answers to A.
Kept dialogues land in --out; a dialogue the checker could not judge goes to <out>.rejects.jsonl; reruns resume.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .schema import Dialogue, UserTurn
from .teacher import Client, TeacherError, extract_json

PROMPT = """You audit annotations in training data for a real-time voice assistant that drafts its reply while \
the user is still speaking. For each numbered user turn you get:
- HEARD: the words the assistant has heard at the annotated point
- REST: the words the user says after that point
- REPLY: the assistant's reply to the whole turn
and for pivot turns also:
- BEFORE: the words before a late clause that should change the right reply
- PRE_REPLY: the reply that was meant to fit BEFORE

Question a: having heard only HEARD, could the assistant already give REPLY, or a reply with the same content? \
Answer true only if nothing in REST changes or adds to what the reply should say.
Question b (pivot turns only, else null): is PRE_REPLY a fitting reply to BEFORE, and does the rest of the turn \
make PRE_REPLY clearly wrong?

{turns}

Answer with JSON only: {{"turns": [{{"a": true, "b": null}}]}}, one entry per numbered turn, in order."""


def render(d: Dialogue) -> str:
    parts = []
    for i, t in enumerate(d.turns, 1):
        w = t.words
        lines = [
            f"Turn {i}{' (pivot)' if t.is_pivot else ''}",
            f"HEARD: {' '.join(w[: t.info])}",
            f"REST: {' '.join(w[t.info :]) or '(nothing)'}",
            f"REPLY: {t.reply}",
        ]
        if t.is_pivot:
            lines += [f"BEFORE: {' '.join(w[: t.pivot])}", f"PRE_REPLY: {t.pre_pivot_reply}"]
        parts.append("\n".join(lines))
    return PROMPT.format(turns="\n\n".join(parts))


def apply(d: Dialogue, verdicts: list) -> tuple[Dialogue, dict]:
    """The checked dialogue and what changed."""
    if len(verdicts) != len(d.turns) or not all(isinstance(v, dict) for v in verdicts):
        raise ValueError(f"{len(verdicts)} verdicts for {len(d.turns)} turns")
    turns: list[UserTurn] = []
    moved = unpivoted = 0
    for t, v in zip(d.turns, verdicts, strict=True):
        if t.is_pivot and v.get("b") is not True:
            t = dataclasses.replace(t, pivot=None, pre_info=None, pre_pivot_reply=None)
            unpivoted += 1
        if v.get("a") is not True and t.info < len(t.words):
            t = dataclasses.replace(t, info=len(t.words))
            moved += 1
        turns.append(t)
    return dataclasses.replace(d, turns=turns), {"moved": moved, "unpivoted": unpivoted}


def check_one(client: Client, d: Dialogue, attempts: int = 2) -> tuple[Dialogue | None, dict]:
    err = None
    for _ in range(attempts):
        try:
            verdicts = extract_json(client.complete(render(d))).get("turns")
            return apply(d, verdicts if isinstance(verdicts, list) else [])
        except (TeacherError, ValueError) as e:
            err = f"{type(e).__name__}: {e}"
    return None, {"reason": "checker", "error": err}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--extra-body", type=json.loads, default={"reasoning": {"effort": "medium"}})
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget-usd", type=float, default=None)
    a = ap.parse_args()

    with open(a.input) as f:
        dialogues = [Dialogue.from_json(json.loads(x)) for x in f if x.strip()]
    rejects = a.out.with_suffix(".rejects.jsonl")
    done = set()
    for p in (a.out, rejects):
        if p.exists():
            done |= {json.loads(x)["id"] for x in p.read_text().splitlines() if x.strip()}
    todo = [d for d in dialogues if d.id not in done]
    client = Client(a.provider, a.model, temperature=0.0, extra_body=a.extra_body)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"kept": 0, "rejected": 0, "moved_info": 0, "unpivoted": 0, "reasons": {}}
    with open(a.out, "a") as fo, open(rejects, "a") as fr, ThreadPoolExecutor(a.workers) as ex:
        pending = []
        for d in todo:
            if a.budget_usd is not None and client.usage["cost_usd"] >= a.budget_usd:
                break
            pending.append((d, ex.submit(check_one, client, d)))
            if len(pending) >= a.workers * 4:  # bounded look-ahead so the budget check bites
                _drain(pending[: a.workers], fo, fr, stats)
                pending = pending[a.workers :]
        _drain(pending, fo, fr, stats)
    u = client.usage
    sys.stdout.write(json.dumps(dict(stats, input=len(dialogues), already_done=len(done), usage=u)) + "\n")


def _drain(pending: list, fo, fr, stats: dict) -> None:
    for d, fut in pending:
        checked, info = fut.result()
        if checked is None:
            fr.write(json.dumps(dict(id=d.id, **info)) + "\n")
            stats["rejected"] += 1
            stats["reasons"][info["reason"]] = stats["reasons"].get(info["reason"], 0) + 1
        else:
            fo.write(json.dumps(checked.to_json(), ensure_ascii=False) + "\n")
            stats["kept"] += 1
            stats["moved_info"] += info["moved"]
            stats["unpivoted"] += info["unpivoted"]
    fo.flush()
    fr.flush()


if __name__ == "__main__":
    main()
