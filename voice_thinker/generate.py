"""Generate validated, annotated dialogues for one split with a teacher model (resumable, concurrent).

    python -m voice_thinker.generate --split train --n 4000 --provider nebius --model openai/gpt-oss-120b \
        --seeds data/seeds.jsonl --out data/dialogues/train.jsonl
    python -m voice_thinker.generate --split dev --n 1 --dry-run     # print one prompt, call nothing

A dialogue is kept only if every turn validates (schema.turn_from_teacher) and it follows its plan: the planned
number of turns, pivots exactly on the planned turns, a cue on every planned cue turn. Rejects are logged with their
problems in <out>.rejects.jsonl; a seed in either file is not retried, so reruns resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .schema import Dialogue, turn_from_teacher
from .seeds import Seed, load_or_fetch
from .teacher import EARLY_TAIL, Client, Plan, TeacherError, extract_json, plan_for, prompt_for

SEED_POOL = 10_000  # seeds fetched once for every split; the splits take disjoint hash buckets of it


def dialogue_id(seed: Seed) -> str:
    return f"{seed.source}-{seed.id}"


def check(raw: dict, plan: Plan) -> tuple[list, list[str]]:
    turns = raw.get("turns")
    if not isinstance(turns, list):
        return [], ["no turns list"]
    problems = [] if len(turns) == plan.n_turns else [f"{len(turns)} turns, plan has {plan.n_turns}"]
    parsed = []
    for i, t in enumerate(turns if isinstance(turns, list) else []):
        if not isinstance(t, dict):
            problems.append(f"turn {i + 1} is not an object")
            continue
        turn, p = turn_from_teacher(t)
        problems += [f"turn {i + 1}: {x}" for x in p]
        if turn is None:
            continue
        if turn.is_pivot != (i in plan.pivots):
            problems.append(f"turn {i + 1}: pivot {turn.is_pivot}, plan {i in plan.pivots}")
        if i in plan.cues and not turn.cues:
            problems.append(f"turn {i + 1}: planned cue missing")
        if i in plan.early and len(turn.words) - turn.info < EARLY_TAIL:
            problems.append(f"turn {i + 1}: early turn with {len(turn.words) - turn.info} words after [INFO]")
        parsed.append(turn)
    return parsed, problems


def one(client: Client, seed: Seed, split: str, attempts: int) -> tuple[Dialogue | None, dict]:
    plan = plan_for(seed)
    prompt = prompt_for(seed, plan)
    log: dict = {"id": dialogue_id(seed), "attempts": []}
    for _ in range(attempts):
        try:
            raw = extract_json(client.complete(prompt))
        except (TeacherError, ValueError) as e:
            log["attempts"].append([f"{type(e).__name__}: {e}"])
            continue
        turns, problems = check(raw, plan)
        if not problems:
            return Dialogue(
                id=f"{seed.source}-{seed.id}",
                split=split,
                seed_source=seed.source,
                seed_id=seed.id,
                teacher=f"{client.provider}:{client.model}",
                turns=turns,
            ), log
        log["attempts"].append(problems)
        log["last_raw"] = raw
    return None, log


def _done(path: Path, key: str) -> set:
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(line)[key] for line in f if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=("train", "dev", "test", "test_t2"))
    ap.add_argument("--n", type=int, required=True, help="dialogues to keep in this split (total, across reruns)")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--extra-body", type=json.loads, default=None, help='e.g. \'{"reasoning_effort": "low"}\'')
    ap.add_argument("--seeds", type=Path, default=Path("data/seeds.jsonl"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--budget-usd", type=float, default=None, help="stop starting dialogues once this is spent")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    a = ap.parse_args()

    pool = [s for s in load_or_fetch(a.seeds, SEED_POOL) if s.split == a.split]
    # Hash order mixes the sources, so any prefix of a run (the pilot) has the planned source shares.
    pool.sort(key=lambda s: hashlib.sha256(dialogue_id(s).encode()).hexdigest())
    if a.dry_run:
        sys.stdout.write(prompt_for(pool[0], plan_for(pool[0])) + "\n")
        return
    if a.out is None:
        ap.error("--out is required unless --dry-run")
    rejects = a.out.with_suffix(".rejects.jsonl")
    kept_ids = _done(a.out, "id")
    tried = kept_ids | _done(rejects, "id")
    need = a.n - len(kept_ids)
    todo = [s for s in pool if dialogue_id(s) not in tried]
    client = Client(a.provider, a.model, a.temperature, extra_body=a.extra_body)
    kept, n_rej = 0, 0
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def may_start() -> bool:
        under_budget = a.budget_usd is None or client.usage["cost_usd"] < a.budget_usd
        return under_budget and kept + len(futures) < need and len(futures) < a.workers

    with open(a.out, "a") as fo, open(rejects, "a") as fr, ThreadPoolExecutor(a.workers) as ex:
        it, futures = iter(todo), set()
        while True:
            while may_start():
                s = next(it, None)
                if s is None:
                    break
                futures.add(ex.submit(one, client, s, a.split, a.attempts))
            if not futures:
                break
            fut = next(as_completed(futures))
            futures.remove(fut)
            d, log = fut.result()
            # Every finished dialogue is written, so no paid call is thrown away.
            if d is not None:
                fo.write(json.dumps(d.to_json(), ensure_ascii=False) + "\n")
                fo.flush()
                kept += 1
            else:
                fr.write(json.dumps(log, ensure_ascii=False) + "\n")
                fr.flush()
                n_rej += 1
    u = client.usage
    sys.stdout.write(
        json.dumps(
            {
                "split": a.split,
                "kept_now": kept,
                "rejected_now": n_rej,
                "total": len(kept_ids) + kept,
                "wanted": a.n,
                "usage": u,
                "usd_per_kept": round(u["cost_usd"] / kept, 5) if kept else None,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
