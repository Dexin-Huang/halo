"""Fresh eval items that no released split has seen, in one command: new seeds, teacher dialogues, the check pass,
dedup against every published dialogue, and expansion into eval items that `voice_thinker.evaluate` scores.

    python -m voice_thinker.fresh --n 40 --out fresh/ [--provider openrouter] [--model openai/gpt-oss-120b]
    python -m voice_thinker.evaluate --items fresh/eval.jsonl --seeds 0 1 2 --out fresh/base.json
    python -m voice_thinker.evaluate --items fresh/eval.jsonl --seeds 0 1 2 --out fresh/ours.json \
        --adapter Slothful928/inkling2-mini-voice-thinker-lora

Seeds come from the same three sources as the released data, through pages drawn with another pool seed
(FRESH_POOL_SEED), and any seed whose (source, row) a published dialogue used is dropped, so the fresh dialogues
start from situations the model was not trained or tuned on. Dialogues near-duplicate to any published one are
dropped too. Generation and the check pass use the released settings (teacher temperature 0.8, check at 0,
gpt-oss-120b at medium reasoning effort); any OpenAI-compatible provider in teacher.PROVIDERS works, with its key in
the environment (OPENROUTER_API_KEY or NEBIUS_API_KEY). Every step resumes from its file in --out; seeds are not
retried once tried. Costs about $0.005 per kept dialogue with gpt-oss-120b on OpenRouter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

from .dedup import dedup
from .expand import eval_items
from .generate import dialogue_id, one
from .schema import Dialogue
from .seeds import load_or_fetch
from .teacher import Client
from .verify import check_one

DATASET = "Slothful928/inkling2-voice-thinker"
PUBLISHED = ("dialogues/train.jsonl", "dialogues/dev.jsonl", "dialogues/test.jsonl", "dialogues/test_t2.jsonl")
FRESH_POOL_SEED = 1
GPT_OSS_BODY = {"reasoning": {"effort": "medium"}}


def read_dialogues(path: Path) -> list[Dialogue]:
    if not path.exists():
        return []
    with open(path) as f:
        return [Dialogue.from_json(json.loads(line)) for line in f if line.strip()]


def append(path: Path, rows: list) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, help="fresh dialogues to keep after the check pass and dedup")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--extra-body", type=json.loads, default=GPT_OSS_BODY)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dataset", default=DATASET, help="the published dataset whose dialogues are excluded")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gen_p, chk_p, tried_p = a.out / "dialogues.jsonl", a.out / "checked.jsonl", a.out / "tried.jsonl"

    published = [
        d for f in PUBLISHED for d in read_dialogues(Path(hf_hub_download(a.dataset, f, repo_type="dataset")))
    ]
    used = {(d.seed_source, d.seed_id) for d in published}
    tried = {json.loads(x)["id"] for x in tried_p.read_text().splitlines()} if tried_p.exists() else set()
    pool = [
        s
        for s in load_or_fetch(a.out / "seeds.jsonl", max(200, 5 * a.n), seed=FRESH_POOL_SEED)
        if (s.source, s.id) not in used and dialogue_id(s) not in tried
    ]
    pool.sort(key=lambda s: hashlib.sha256(dialogue_id(s).encode()).hexdigest())

    teacher = Client(a.provider, a.model, 0.8, extra_body=a.extra_body)
    checker = Client(a.provider, a.model, temperature=0.0, extra_body=a.extra_body)
    kept = dedup({"published": published, "train": read_dialogues(chk_p)})[0]["train"]
    with ThreadPoolExecutor(a.workers) as ex:
        while len(kept) < a.n and pool:
            batch, pool = pool[: a.n - len(kept)], pool[a.n - len(kept) :]
            append(tried_p, [{"id": dialogue_id(s)} for s in batch])
            made = [d for d, _ in ex.map(lambda s: one(teacher, s, "fresh", 2), batch) if d is not None]
            append(gen_p, [d.to_json() for d in made])
            checked = [d for d, _ in ex.map(lambda d: check_one(checker, d), made) if d is not None]
            append(chk_p, [d.to_json() for d in checked])
            # "train" is dedup's lowest priority: a fresh dialogue near any published one is the one dropped.
            kept = dedup({"published": published, "train": read_dialogues(chk_p)})[0]["train"]
    kept = kept[: a.n]
    items = eval_items(kept)
    with open(a.out / "eval.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    usage = {k: round(teacher.usage.get(k, 0) + checker.usage.get(k, 0), 5) for k in teacher.usage}
    sys.stdout.write(json.dumps({"dialogues": len(kept), "items": len(items), "usage": usage}) + "\n")


if __name__ == "__main__":
    main()
