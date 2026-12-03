"""The teacher: its prompt, the per-dialogue plan that fixes the label mix, and an OpenAI-compatible client.

The plan (number of user turns, which turns pivot, which carry an emotional cue) is drawn from the seed, not left to
the teacher, so the label distribution is controlled. API keys are read from the environment and never logged.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .seeds import Seed

PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
PROVIDER_BODY = {"openrouter": {"usage": {"include": True}}}  # makes OpenRouter report the charged cost
PIVOT_SHARE, CUE_SHARE, TURNS = 0.25, 0.5, (3, 5)
EARLY_SHARE, EARLY_TAIL = 0.65, 6  # share of non-pivot turns that make their point early, and words after [INFO]


@dataclass(frozen=True)
class Plan:
    n_turns: int
    pivots: tuple  # 0-based user-turn indices that must pivot
    cues: tuple  # 0-based user-turn indices that must carry at least one [CUE:...]
    early: tuple = ()  # 0-based non-pivot turns whose [INFO] must have at least EARLY_TAIL words after it


def plan_for(seed: Seed) -> Plan:
    rng = random.Random(f"plan:{seed.source}:{seed.id}")
    n = rng.randint(*TURNS)
    pivots = tuple(i for i in range(n) if rng.random() < PIVOT_SHARE)
    cues = tuple(i for i in range(n) if rng.random() < CUE_SHARE)
    early = tuple(i for i in range(n) if i not in pivots and rng.random() < EARLY_SHARE)
    return Plan(n, pivots, cues, early)


INSTRUCTIONS = """You write training data for the "thinker" of a real-time voice assistant. Write one spoken \
conversation between a USER and a friendly voice ASSISTANT, grounded in the scenario below.

USER turns are live speech-recognition transcripts: lowercase, little punctuation, natural fillers (um, uh, like, you \
know), occasional restarts. Each USER turn is 15 to 45 words. In most turns the user gets to the point early and then \
keeps talking (a detail, an aside, a trailing "you know" or "anyway"), the way people do, so the reply is clear well \
before the turn ends.
ASSISTANT replies are spoken: one or two short sentences, warm and natural, plain words. No lists, markdown, symbols, \
emoji, links, parentheses or digits (write numbers as words). Never mention being an AI.

Annotate every USER turn with markers placed BETWEEN words (a marker is not a word):
- [INFO]: required in EVERY user turn, exactly once: the earliest point from which the assistant's final reply to \
this turn is already clear. If it only becomes clear with the last word, put [INFO] after the last word.
- [CUE:filler] where the user says something surprising or emotional; filler is the 1 to 3 word vocal reaction \
the assistant would make right then, such as "oh no", "wow" or "oh nice".
- Pivot turns only: the turn first heads one way, then a late clause changes what the right reply is (for example \
"...so i'm flying out [PREINFO] friday and i can't wait [PIVOT] well actually they just cancelled the [INFO] whole \
trip"). The three markers appear in exactly this order: [PREINFO] (the reply to the first part is clear), then \
[PIVOT] (the late clause starts), then [INFO] (the final reply is clear). At least three words follow [PIVOT]. Give \
"pre_pivot_reply": the reply that would have fit the turn without the late clause.

PLAN (follow exactly):
- {n_turns} USER turns, each followed by one ASSISTANT reply.
- Pivot turns (1-based): {pivots}. Every other turn has no [PIVOT] or [PREINFO] and "pre_pivot_reply": null.
- Turns that must contain at least one [CUE:...]: {cues}. Other turns may have cues only if natural.
- Early turns (1-based): {early}. In these the user makes the point first: at least {tail} words follow [INFO] (a \
detail, an aside, a trailing remark that does not change the reply).

SCENARIO ({source}): {text}

Answer with JSON only, no prose:
{{"turns": [{{"user": "<transcript with markers>", "reply": "<assistant reply>", "pre_pivot_reply": null}}]}}"""


def prompt_for(seed: Seed, plan: Plan) -> str:
    def one_based(ix):
        return ", ".join(str(i + 1) for i in ix) or "none"

    return INSTRUCTIONS.format(
        n_turns=plan.n_turns,
        pivots=one_based(plan.pivots),
        cues=one_based(plan.cues),
        early=one_based(plan.early),
        tail=EARLY_TAIL,
        source=seed.source,
        text=seed.text,
    )


class TeacherError(RuntimeError):
    pass


@dataclass
class Client:
    provider: str
    model: str
    temperature: float = 0.8
    max_tokens: int = 4096
    extra_body: dict | None = None
    timeout: float = 180.0

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown provider {self.provider!r}; one of {sorted(PROVIDERS)}")
        self.base_url, self.key_env = PROVIDERS[self.provider]
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    def _record(self, usage: dict) -> None:
        """Accumulate a reply's usage; OpenRouter reports the charged cost in usage.cost."""
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            self.usage["cost_usd"] += float(usage.get("cost") or 0.0)

    def complete(self, prompt: str, tries: int = 6) -> str:
        key = os.environ.get(self.key_env)
        if not key:
            raise TeacherError(f"{self.key_env} is not set")
        body = dict(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **PROVIDER_BODY.get(self.provider, {}),
            **(self.extra_body or {}),
        )
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                self._record(out.get("usage") or {})
                return out["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code not in (408, 409, 429, 500, 502, 503, 504) or i == tries - 1:
                    raise TeacherError(f"HTTP {e.code} from {self.provider}") from None
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                if i == tries - 1:
                    raise TeacherError(f"{type(e).__name__} from {self.provider}") from None
            time.sleep(min(60, 2**i))
        raise AssertionError("unreachable")


def extract_json(text: str) -> dict:
    """The first JSON object in a reply, tolerating code fences and leading prose."""
    text = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text.strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj
