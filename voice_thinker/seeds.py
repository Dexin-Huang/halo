"""Seeds for teacher dialogues: situations and personas from openly licensed datasets, fetched page by page through
the Hugging Face datasets-server (no full download), and assigned to splits by a hash of their identity so that train
and eval dialogues never share a seed.

| source                                          | licence    | seed text                         |
|-------------------------------------------------|------------|-----------------------------------|
| allenai/soda (train)                            | CC BY 4.0  | the situation narrative           |
| google/Synthetic-Persona-Chat (train)           | CC BY 4.0  | the first speaker's persona lines |
| HuggingFaceTB/everyday-conversations-llama3.1-2k (train_sft) | Apache-2.0 | topic and subtopic   |
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100
PACE_S = 1.0  # seconds between datasets-server pages


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    split: str
    rows: int  # rows in the split (datasets-server /size, 2026-12-03)
    share: float  # share of seeds drawn from this source

    def text(self, row: dict) -> str | None:
        if self.name == "soda":
            return row.get("narrative")
        if self.name == "persona":
            return " ".join(str(row.get("user 1 personas", "")).split()) or None
        topic, sub = row.get("topic"), row.get("subtopic")
        return f"{topic}: {sub}" if topic else None


SOURCES = (
    Source("soda", "allenai/soda", "train", 1_191_582, 0.55),
    Source("persona", "google/Synthetic-Persona-Chat", "train", 8_938, 0.30),
    Source("everyday", "HuggingFaceTB/everyday-conversations-llama3.1-2k", "train_sft", 2_260, 0.15),
)
# Split buckets of the seed hash (0-99); eval splits come from disjoint seed rows.
BUCKETS = {"dev": range(0, 5), "test": range(5, 12), "test_t2": range(12, 17), "train": range(17, 100)}


@dataclass(frozen=True)
class Seed:
    source: str
    id: str
    text: str

    @property
    def split(self) -> str:
        b = int.from_bytes(hashlib.sha256(f"{self.source}:{self.id}".encode()).digest()[:4], "big") % 100
        return next(name for name, r in BUCKETS.items() if b in r)


def _get(params: dict, tries: int = 8) -> dict:
    """One rows page; anonymous datasets-server calls are rate-limited, so pace them and honour Retry-After."""
    url = f"{ROWS_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            time.sleep(PACE_S)
            return out
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or min(120, 5 * 2**i)))
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
            time.sleep(min(120, 5 * 2**i))
    raise AssertionError("unreachable")


def fetch(source: Source, n: int, seed: int = 0) -> list[Seed]:
    """About n seeds from pages at offsets drawn without replacement (deterministic for a seed)."""
    rng = random.Random(f"{source.name}:{seed}")
    pages = list(range(0, source.rows, PAGE))
    rng.shuffle(pages)
    out: list[Seed] = []
    for off in pages:
        if len(out) >= n:
            break
        data = _get(
            {"dataset": source.dataset, "config": "default", "split": source.split, "offset": off, "length": PAGE}
        )
        for r in data.get("rows", []):
            text = source.text(r["row"])
            if text:
                out.append(Seed(source.name, str(r["row_idx"]), " ".join(text.split())))
    return out[:n]


def load_or_fetch(cache: Path, total: int, seed: int = 0) -> list[Seed]:
    """All sources' seeds, cached as JSONL; total is split across sources by share."""
    if cache.exists():
        with open(cache) as f:
            return [Seed(**json.loads(line)) for line in f if line.strip()]
    seeds = [s for src in SOURCES for s in fetch(src, round(total * src.share), seed)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as f:
        for s in seeds:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    return seeds
