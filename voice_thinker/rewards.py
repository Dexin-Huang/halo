"""The offline-GRPO reward: deterministic rules plus reply similarity to the label (no LLM judge).

    partial call:  R = valid * (0.30 spoken + 0.25 leak + 0.25 draft_or_wait + 0.20 draft_sim) - length penalty
    final call:    R = valid * (0.30 spoken + 0.50 commit_or_revise + 0.20 revise_sim) - length penalty

- valid: the output parses (protocol.parse); an invalid output scores 0 before the penalty.
- spoken: spoken_score of the reply; 1 when there is nothing to voice (a wait or a commit).
- leak: the leak kind equals the label's. draft_or_wait / commit_or_revise: the decision equals the label's.
- draft_sim / revise_sim: similarity of the reply to the label's reply; 1 when both wait or both commit; 0 when the
  decision is wrong.
- length penalty: 0.05 per reply word over PENALTY_FROM.
"""

from __future__ import annotations

from .spoken import spoken_score

PENALTY_FROM, PENALTY_PER_WORD = 35, 0.05
W_PARTIAL = {"spoken": 0.30, "leak": 0.25, "decision": 0.25, "sim": 0.20}
W_FINAL = {"spoken": 0.30, "decision": 0.50, "sim": 0.20}


def label_reply(item: dict) -> str | None:
    lab = item["label"]
    return lab["revise"] if item["call"] == "final" else lab["draft"]


def pairs(item: dict, parsed) -> list:
    """The (reply, label reply) pair this reward needs a similarity for, if any."""
    want, got = label_reply(item), parsed.reply if parsed.valid else None
    return [(got, want)] if got and want else []


def reward(item: dict, parsed, sims: dict) -> tuple[float, dict]:
    """(reward, its terms) for one parsed output of an item."""
    lab, final = item["label"], item["call"] == "final"
    reply = parsed.reply if parsed.valid else None
    penalty = PENALTY_PER_WORD * max(0, len((reply or "").split()) - PENALTY_FROM)
    if not parsed.valid:
        return -penalty, {"valid": 0.0}
    want = label_reply(item)
    decision = (reply is None) == (want is None)
    sim = (1.0 if want is None else sims[(reply, want)]) if decision else 0.0
    terms = {"valid": 1.0, "spoken": spoken_score(reply) if reply else 1.0, "decision": float(decision), "sim": sim}
    if final:
        w = W_FINAL
    else:
        w = W_PARTIAL
        terms["leak"] = float(parsed.kind == lab["kind"])
    return sum(w[k] * terms[k] for k in w) - penalty, terms
