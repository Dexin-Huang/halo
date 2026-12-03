"""Thinker metrics over scored records, with bootstrap confidence intervals over dialogues.

A record is one model output for one eval item at one sampling seed:
    {"item": <eval item>, "seed": int, "parsed": protocol.Parsed, "leak_tokens": int | None}
`sim(pairs) -> list[float]` is a batched cosine similarity of reply texts (similarity.py in production).

Pre-registered constants (docs/plan.md §6): speech rate, the usable-draft bars and the leak-position budget.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Callable

from .protocol import LEAK_KINDS
from .spoken import spoken_score

WORDS_PER_SECOND = 2.5  # 150 words per minute
USABLE_SIM_LATE, USABLE_SIM_REF = 0.80, 0.50
LEAK_TOKEN_BUDGET = 8
HEADLINE = ("format_validity", "spoken_style", "leak_f1", "decision_ba", "early_draft_agreement")

Sim = Callable[[list], list]


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _turns(records: list) -> dict:
    """{(seed, dialogue, turn): {"partials": [records sorted by k], "final": record | None}}."""
    out: dict = defaultdict(lambda: {"partials": [], "final": None})
    for r in records:
        it = r["item"]
        g = out[(r["seed"], it["dialogue_id"], it["turn"])]
        if it["call"] == "final":
            g["final"] = r
        else:
            g["partials"].append(r)
    for g in out.values():
        g["partials"].sort(key=lambda r: r["item"]["k"])
    return out


def macro_f1(truth: list, pred: list, classes=LEAK_KINDS) -> float:
    """Macro-F1 over the classes present in truth (an absent class would add a free 1.0)."""
    f1s = []
    for c in (c for c in classes if c in truth):
        tp = sum(t == c and p == c for t, p in zip(truth, pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(truth, pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(truth, pred, strict=True))
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return _mean(f1s)


def balanced_accuracy(truth: list, pred: list) -> float:
    recalls = []
    for c in sorted(set(truth)):
        idx = [i for i, t in enumerate(truth) if t == c]
        recalls.append(_mean(pred[i] == c for i in idx))
    return _mean(recalls)


def needed_pairs(records: list) -> set:
    """Every (a, b) text pair the metrics compare, so similarities can be computed in one batch."""
    pairs = set()
    for g in _turns(records).values():
        ps = g["partials"]
        if not ps or ps[0]["item"]["pivot"]:
            continue
        late = ps[-1]["parsed"].draft if ps[-1]["parsed"].valid else None
        ref = ps[0]["item"]["reply"]
        if late:
            pairs.add((late, ref))
        for r in ps:
            d = r["parsed"].draft if r["parsed"].valid else None
            if d:
                pairs.add((d, ref))
                if late:
                    pairs.add((d, late))
    return pairs


def compute(records: list, sims: dict) -> dict:
    """All metrics; sims maps every pair of needed_pairs(records) to its similarity."""
    partial = [r for r in records if r["item"]["call"] == "partial"]
    final = [r for r in records if r["item"]["call"] == "final"]
    valid = [r for r in records if r["parsed"].valid]
    replies = [r["parsed"].reply for r in valid if r["parsed"].reply]
    m = {
        "n_records": len(records),
        "format_validity": _mean(r["parsed"].valid for r in records),
        "spoken_style": _mean(spoken_score(x) for x in replies),
        "leak_f1": macro_f1(
            [r["item"]["label"]["kind"] for r in partial],
            [r["parsed"].kind if r["parsed"].valid else None for r in partial],
        ),
        "decision_ba": balanced_accuracy(
            [r["item"]["label"]["decision"] for r in final], [_decision(r["parsed"]) for r in final]
        ),
        "leak_in_budget": _mean(
            r["leak_tokens"] is not None and r["leak_tokens"] <= LEAK_TOKEN_BUDGET
            for r in partial
            if r["parsed"].valid
        ),
        "premature_draft_rate": _mean(
            r["parsed"].valid and r["parsed"].draft is not None for r in partial if r["item"]["label"]["draft"] is None
        ),
        "draft_when_due": _mean(
            r["parsed"].valid and r["parsed"].draft is not None
            for r in partial
            if r["item"]["label"]["draft"] is not None
        ),
    }
    eda, leads, relevance = [], [], []
    for g in _turns(records).values():
        ps = g["partials"]
        if not ps or ps[0]["item"]["pivot"]:
            continue
        n, ref = ps[0]["item"]["n_words"], ps[0]["item"]["reply"]
        late = ps[-1]["parsed"].draft if ps[-1]["parsed"].valid else None
        drafts = [(r["item"]["k"], r["parsed"].draft) for r in ps if r["parsed"].valid and r["parsed"].draft]
        relevance.append(sims[(late, ref)] if late else 0.0)
        eda.append(sims[(drafts[0][1], late)] if drafts and late else 0.0)
        lead = 0.0
        for k, d in drafts:
            if late and sims[(d, late)] >= USABLE_SIM_LATE and sims[(d, ref)] >= USABLE_SIM_REF:
                lead = (n - k) / WORDS_PER_SECOND
                break
        leads.append(lead)
    m.update(
        early_draft_agreement=_mean(eda),
        reply_relevance=_mean(relevance),
        lead_time_median_s=statistics.median(leads) if leads else 0.0,
        lead_time_share_1s=_mean(x >= 1.0 for x in leads),
        stable_turns=len(leads),
    )
    m["thinker_score"] = _mean(m[k] for k in HEADLINE)
    return m


def _decision(p) -> str | None:
    if not p.valid:
        return None
    return "commit" if p.commit else "revise"


def bootstrap(records: list, sims: dict, keys: tuple, n: int = 1000, seed: int = 0) -> dict:
    """95% percentile intervals of each metric, resampling dialogues (all their items and seeds) with replacement."""
    by_dialogue: dict = defaultdict(list)
    for r in records:
        by_dialogue[r["item"]["dialogue_id"]].append(r)
    ids = sorted(by_dialogue)
    rng = random.Random(seed)
    draws: dict = {k: [] for k in keys}
    for _ in range(n):
        sample = []
        for j, d in enumerate(rng.choices(ids, k=len(ids))):
            # Re-key each draw so a dialogue drawn twice counts as two dialogues.
            sample += [dict(r, item=dict(r["item"], dialogue_id=f"{d}#{j}")) for r in by_dialogue[d]]
        mm = compute(sample, sims)
        for k in keys:
            draws[k].append(mm[k])
    out = {}
    for k, xs in draws.items():
        xs.sort()
        out[k] = [xs[int(0.025 * (n - 1))], xs[int(0.975 * (n - 1))]]
    return out
