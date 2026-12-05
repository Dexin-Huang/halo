"""The eval command: score a model as a voice-agent thinker, offline, with no API keys.

    python -m voice_thinker.evaluate --model thinkingmachines/Inkling-2-Mini \
        [--adapter <hub repo or path>] --items <eval JSONL, local or hf://datasets/<repo>/<file>> \
        --seeds 0 1 2 --out report.json [--regression]

It runs every item at each seed (temperature 0.7), parses the outputs with the protocol grammar, and reports the
metrics of metrics.py with 95% bootstrap intervals over dialogues, per-seed values, and (with --regression) the
general-capability checks of regression.py. Items follow expand.eval_items; any JSONL in that schema works, so fresh
items made with `python -m voice_thinker.fresh` (new seeds, no overlap with any released split) are scored the same way.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import metrics
from .expand import call_of
from .protocol import messages, parse
from .regression import run_all
from .runner import Runner, generate_cached
from .similarity import Similarity


def read_items(spec: str) -> list:
    if spec.startswith("hf://datasets/"):
        owner, repo, filename = spec[len("hf://datasets/") :].split("/", 2)
        spec = hf_hub_download(f"{owner}/{repo}", filename, repo_type="dataset")
    with open(spec) as f:
        return [json.loads(line) for line in f if line.strip()]


def score(runner, items: list, seeds: list, temperature: float, sim, cache: Path | None = None) -> tuple[dict, list]:
    convs = [messages(call_of(it)) for it in items]
    ids = [it["id"] for it in items]
    records, t0 = [], time.time()
    for s in seeds:
        for it, o in zip(items, generate_cached(runner, convs, ids, s, temperature, cache), strict=True):
            records.append(
                {
                    "item": it,
                    "seed": s,
                    "parsed": parse(o.text, it["call"] == "final"),
                    "leak_tokens": o.leak_tokens,
                    "text": o.text,
                }
            )
    gen_s = time.time() - t0
    sims = sim.table(metrics.needed_pairs(records))
    report = {
        "metrics": metrics.compute(records, sims),
        "ci95": metrics.bootstrap(
            records, sims, metrics.HEADLINE + ("thinker_score", "lead_time_median_s", "lead_time_share_1s")
        ),
        "per_seed": {s: metrics.compute([r for r in records if r["seed"] == s], sims) for s in seeds},
        "generation_seconds": round(gen_s, 1),
    }
    return report, records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model-class", default=None, help="transformers class; default: the checkpoint's architecture")
    ap.add_argument("--items", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument(
        "--max-batch-tokens",
        type=int,
        default=None,
        help="cap on padded prompt tokens per batch (bounds prefill memory; 49152 fits an H200 at batch 64)",
    )
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke runs)")
    ap.add_argument("--regression", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, default=None, help="also write every raw output as JSONL")
    ap.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="directory keeping each finished seed's outputs, reused when the command is rerun",
    )
    a = ap.parse_args()

    items = read_items(a.items)[: a.limit]
    runner = Runner(a.model, a.adapter, a.model_class, batch_size=a.batch_size, max_batch_tokens=a.max_batch_tokens)
    report, records = score(runner, items, a.seeds, a.temperature, Similarity(), a.cache)
    report.update(
        model=a.model, adapter=a.adapter, items=a.items, n_items=len(items), seeds=a.seeds, temperature=a.temperature
    )
    if a.regression:
        report["regression"] = run_all(runner)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    if a.outputs:
        with open(a.outputs, "w") as f:
            for r in records:
                f.write(json.dumps({"id": r["item"]["id"], "seed": r["seed"], "text": r["text"]}) + "\n")
    m = report["metrics"]
    sys.stdout.write(
        json.dumps(
            {
                k: round(m[k], 4)
                for k in metrics.HEADLINE + ("thinker_score", "lead_time_median_s", "lead_time_share_1s")
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
