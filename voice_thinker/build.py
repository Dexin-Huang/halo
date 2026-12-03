"""Build the released dataset from generated dialogues: dedup across splits, expand, add general-chat replay.

    python -m voice_thinker.build --dialogues data/dialogues --out data/release

Reads <dialogues>/{train,dev,test,test_t2}.jsonl (generate.py output) and writes:
- sft/train.jsonl     SFT rows (expand.train_rows) plus REPLAY_SHARE UltraChat train_sft conversations
- calls/train.jsonl   every expanded call of the train dialogues (the pool offline GRPO samples from)
- eval/{dev,test,test_t2}.jsonl   eval items
- dialogues/*.jsonl   the deduplicated dialogues, and stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from .dedup import dedup
from .expand import eval_items, read_dialogues, train_rows, write_jsonl

SPLITS = ("dev", "test", "test_t2", "train")
REPLAY_SHARE = 0.15


def replay_rows(n: int) -> list:
    """The first exchange (user, assistant) of the first n UltraChat train_sft conversations (MIT), streamed, with no
    thinker prompt. One exchange keeps the replay's token share near its row share."""
    out = []
    for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
        out.append(
            {
                "id": f"ultrachat-{r['prompt_id']}",
                "call": "replay",
                "reasoning_effort": "none",
                "messages": r["messages"][:2],
            }
        )
        if len(out) >= n:
            break
    return out


def stats(items: list) -> dict:
    partial = [it for it in items if it["call"] == "partial"]
    final = [it for it in items if it["call"] == "final"]
    return {
        "items": len(items),
        "partial": len(partial),
        "final": len(final),
        "leak": Counter(it["label"]["kind"] for it in partial),
        "wait": sum(it["label"]["draft"] is None for it in partial),
        "final_case": Counter(it["label"]["case"] for it in final),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dialogues", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-replay", action="store_true", help="skip the UltraChat download (CPU checks)")
    a = ap.parse_args()
    splits = {s: read_dialogues(a.dialogues / f"{s}.jsonl") for s in SPLITS if (a.dialogues / f"{s}.jsonl").exists()}
    kept, dropped = dedup(splits)
    report: dict = {"dropped_duplicates": [list(x) for x in dropped], "splits": {}}
    for name, ds in kept.items():
        write_jsonl(a.out / "dialogues" / f"{name}.jsonl", [d.to_json() for d in ds])
        items = eval_items(ds)
        report["splits"][name] = dict(dialogues=len(ds), **stats(items))
        if name == "train":
            rows = train_rows(ds)
            n_replay = 0 if a.no_replay else round(len(rows) * REPLAY_SHARE / (1 - REPLAY_SHARE))
            rows += replay_rows(n_replay) if n_replay else []
            write_jsonl(a.out / "sft" / "train.jsonl", rows)
            write_jsonl(a.out / "calls" / "train.jsonl", items)
            report["splits"][name].update(sft_rows=len(rows), replay_rows=n_replay)
        else:
            write_jsonl(a.out / "eval" / f"{name}.jsonl", items)
    (a.out / "stats.json").write_text(json.dumps(report, indent=2, default=dict))
    sys.stdout.write(
        json.dumps({k: {kk: v[kk] for kk in ("dialogues", "items")} for k, v in report["splits"].items()}) + "\n"
    )


if __name__ == "__main__":
    main()
