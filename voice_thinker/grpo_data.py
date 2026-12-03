"""Offline-GRPO data: sample K completions per call from a model, score them with rewards.py, write Halo's rows.

    python -m voice_thinker.grpo_data sample --model thinkingmachines/Inkling-2-Mini --adapter <sft adapter> \
        --items data/eval/train_calls.jsonl --n-calls 2000 --k 8 --out data/grpo/samples.jsonl
    python -m voice_thinker.grpo_data rows --items data/eval/train_calls.jsonl --samples data/grpo/samples.jsonl \
        --out data/grpo/rows.jsonl

Rows follow Halo's offline GRPO format: one group per row, {"prompt", "completions", "rewards"}. A group whose
rewards are all equal trains nothing (its advantages are 0) and is dropped. Calls are drawn from the TRAIN split's
expanded items (expand.eval_items on train dialogues), never from an eval split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .evaluate import read_items
from .expand import call_of
from .protocol import messages, parse
from .rewards import pairs, reward
from .runner import Runner, generate_cached
from .similarity import Similarity

FINAL_SHARE = 0.4


def choose_calls(items: list, n: int, seed: int = 0) -> list:
    """n calls: FINAL_SHARE final calls (pivot and mismatch cases first), the rest partial, at random otherwise."""
    rng = random.Random(seed)
    finals = [it for it in items if it["call"] == "final"]
    partials = [it for it in items if it["call"] == "partial"]
    rng.shuffle(finals)
    rng.shuffle(partials)
    finals.sort(key=lambda it: it["label"]["case"] == "stable")  # stable sort keeps the shuffle within a case
    nf = min(len(finals), round(n * FINAL_SHARE))
    return finals[:nf] + partials[: n - nf]


def build_rows(items: list, samples: list, sim) -> tuple[list, dict]:
    by_id = {it["id"]: it for it in items}
    scored = []
    for s in samples:
        it = by_id[s["id"]]
        parsed = [parse(t, it["call"] == "final") for t in s["outputs"]]
        scored.append((it, s["outputs"], parsed))
    need = {p for it, _, ps in scored for x in ps for p in pairs(it, x)}
    sims = sim.table(need)
    rows, kept, flat = [], 0, 0
    for it, outs, ps in scored:
        rs = [reward(it, p, sims)[0] for p in ps]
        if max(rs) - min(rs) < 1e-9:
            flat += 1
            continue
        kept += 1
        rows.append(
            {
                "id": it["id"],
                "prompt": messages(call_of(it)),
                "reasoning_effort": "none",
                "completions": [[{"role": "assistant", "content": o}] for o in outs],
                "rewards": rs,
            }
        )
    return rows, {"groups": len(scored), "kept": kept, "flat_dropped": flat}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    s.add_argument("--adapter", default=None)
    s.add_argument("--model-class", default=None, help="transformers class; default: the checkpoint's architecture")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--n-calls", type=int, default=2000)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--temperature", type=float, default=0.9)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--max-batch-tokens", type=int, default=None, help="cap on padded prompt tokens per batch")
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rows")
    r.add_argument("--items", type=Path, required=True)
    r.add_argument("--samples", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    items = read_items(str(a.items))
    if a.cmd == "sample":
        calls = choose_calls(items, a.n_calls)
        runner = Runner(
            a.model, a.adapter, a.model_class, batch_size=a.batch_size, max_batch_tokens=a.max_batch_tokens
        )
        convs = [messages(call_of(it)) for it in calls]
        ids = [it["id"] for it in calls]
        cache = a.out.with_name(a.out.stem + ".cache")  # one file per finished sample index, reused on a rerun
        outs = [generate_cached(runner, convs, ids, j, a.temperature, cache) for j in range(a.k)]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            for i, it in enumerate(calls):
                f.write(json.dumps({"id": it["id"], "outputs": [outs[j][i].text for j in range(a.k)]}) + "\n")
        sys.stdout.write(json.dumps({"calls": len(calls), "k": a.k, "out": str(a.out)}) + "\n")
        return
    with open(a.samples) as f:
        samples = [json.loads(line) for line in f if line.strip()]
    rows, stats = build_rows(items, samples, Similarity())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    sys.stdout.write(json.dumps(dict(stats, out=str(a.out))) + "\n")


if __name__ == "__main__":
    main()
