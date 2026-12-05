"""Self-distilled replay: replace the general-chat replay rows' answers with the base model's own replies.

The first release replayed UltraChat's reference answers, which come from an older assistant and pulled the tuned
model's general-chat style away from the base (collateral KL 0.48 nats/token). Replaying the base's own greedy
replies to the same prompts keeps the replay rows' purpose, preserving the base on general chat, and targets the
KL directly. Replies cut at --max-new-tokens are dropped rather than trained as truncated answers. Thinker rows pass
through unchanged. Generation is cached per chunk, so a restarted host reuses finished chunks.

    python -m voice_thinker.replay --sft sft/train.jsonl --out sft_selfreplay/train.jsonl --cache <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import Runner, generate_cached

CHUNK = 512


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-batch-tokens", type=int, default=49152)
    a = ap.parse_args()

    with open(a.sft) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    replay = [r for r in rows if r["call"] == "replay"]
    runner = Runner(
        a.model,
        batch_size=a.batch_size,
        max_batch_tokens=a.max_batch_tokens,
        max_new_tokens=a.max_new_tokens,
        reasoning_effort=replay[0]["reasoning_effort"],
    )
    replies = {}
    for i in range(0, len(replay), CHUNK):
        chunk = replay[i : i + CHUNK]
        convs = [r["messages"][:-1] for r in chunk]
        outs = generate_cached(runner, convs, [r["id"] for r in chunk], 0, 0.0, a.cache / f"chunk{i // CHUNK:03d}")
        replies.update({r["id"]: o for r, o in zip(chunk, outs, strict=True)})
    kept = cut = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            if r["call"] == "replay":
                o = replies[r["id"]]
                if o.n_tokens >= a.max_new_tokens or not o.text.strip():
                    cut += 1
                    continue
                r = dict(r, messages=r["messages"][:-1] + [{"role": "assistant", "content": o.text}])
                kept += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sys.stdout.write(json.dumps({"replay_kept": kept, "replay_cut": cut, "rows": len(rows) - cut}) + "\n")


if __name__ == "__main__":
    main()
