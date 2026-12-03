"""Batched generation with Inkling 2 Mini (or any chat model) through transformers, with an optional PEFT adapter.

Inkling 2's chat template has no generation prompt and emits a "Thinking effort level" system message; the runner
renders with reasoning_effort="none" and prefills the assistant text header, as the training rows render, so the
model answers directly. Generation stops at the end of the message.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from transformers import AutoTokenizer

INKLING_ANSWER_PREFIX = "<|message_model|><|content_text|>"
INKLING_STOPS = ("<|end_message|>", "<|content_model_end_sampling|>")


@dataclass
class Output:
    text: str
    n_tokens: int
    leak_tokens: int | None  # generated tokens up to and including the leak tag's close, if it closes


def generate_cached(runner, conversations: list, ids: list, seed: int, temperature: float, cache: Path | None) -> list:
    """runner.generate for one seed, kept in cache/seed{seed}.jsonl so a restarted host reuses a finished seed. A cache
    file written for other items is refused, not reused."""
    path = None if cache is None else Path(cache) / f"seed{seed}.jsonl"
    if path is not None and path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if [r.pop("id") for r in rows] != list(ids):
            raise ValueError(f"{path} holds outputs for other items")
        return [Output(**r) for r in rows]
    outs = runner.generate(conversations, seed=seed, temperature=temperature)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(dict(id=i, **asdict(o))) + "\n" for i, o in zip(ids, outs, strict=True)))
        tmp.replace(path)
    return outs


def load_model(name: str, dtype: str = "bfloat16", device_map: str = "auto", model_class: str | None = None, **kwargs):
    """The checkpoint's own architecture (config.architectures[0]) unless a transformers class is named. Inkling 2
    Mini declares Inkling2LoopForConditionalGeneration, which AutoModelForCausalLM does not map. kwargs go to
    from_pretrained."""
    if model_class is None:
        archs = transformers.AutoConfig.from_pretrained(name).architectures or []
        if not archs:
            raise ValueError(f"{name} declares no architecture; pass a model class")
        model_class = archs[0]
    return getattr(transformers, model_class).from_pretrained(
        name, dtype=getattr(torch, dtype), device_map=device_map, **kwargs
    )


class Runner:
    def __init__(
        self,
        model: str,
        adapter: str | None = None,
        model_class: str | None = None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        batch_size: int = 16,
        max_batch_tokens: int | None = None,
        max_new_tokens: int = 96,
        answer_prefix: str = INKLING_ANSWER_PREFIX,
        stops: tuple = INKLING_STOPS,
        reasoning_effort: str | None = "none",
        load_kwargs: dict | None = None,
    ):
        self.tok = AutoTokenizer.from_pretrained(model)
        if self.tok.pad_token is None:
            raise ValueError("the tokenizer names no pad token")
        self.tok.padding_side = "left"
        self.model = load_model(model, dtype, device_map, model_class, **(load_kwargs or {}))
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size, self.max_batch_tokens, self.max_new_tokens = batch_size, max_batch_tokens, max_new_tokens
        self.answer_prefix, self.reasoning_effort = answer_prefix, reasoning_effort
        self.stop_ids = [self.tok.convert_tokens_to_ids(s) for s in stops]
        if any(i is None or i == self.tok.unk_token_id for i in self.stop_ids):
            raise ValueError(f"stop tokens {stops} are not single tokens of this tokenizer")
        self.has_adapter = adapter is not None

    def render(self, msgs: list) -> str:
        kw = {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}
        return self.tok.apply_chat_template(msgs, tokenize=False, **kw) + self.answer_prefix

    def batches(self, lengths: list) -> list:
        """Prompt indices in length order, cut into batches of at most batch_size rows and, with max_batch_tokens, at
        most that many padded prompt tokens (rows x longest prompt). The budget bounds the prefill's activation
        memory, which grows with the padded tokens; sorting also cuts the padding."""
        out: list = []
        for k in sorted(range(len(lengths)), key=lengths.__getitem__):
            if (
                out
                and len(out[-1]) < self.batch_size
                and (not self.max_batch_tokens or (len(out[-1]) + 1) * lengths[k] <= self.max_batch_tokens)
            ):
                out[-1].append(k)
            else:
                out.append([k])
        return out

    @torch.no_grad()
    def generate(self, conversations: list, seed: int, temperature: float = 0.7) -> list:
        """One Output per conversation, in input order."""
        prompts = [self.render(m) for m in conversations]
        lengths = [len(ids) for ids in self.tok(prompts, add_special_tokens=False)["input_ids"]]
        outs: list = [None] * len(prompts)
        for b, idx in enumerate(self.batches(lengths)):
            enc = self.tok([prompts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(self.model.device)
            torch.manual_seed(seed * 1_000_003 + b)
            gen = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=1.0,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tok.pad_token_id,
            )
            for k, row in zip(idx, gen[:, enc["input_ids"].shape[1] :].tolist(), strict=True):
                ids = []
                for t in row:
                    if t in self.stop_ids or t == self.tok.pad_token_id:
                        break
                    ids.append(t)
                outs[k] = Output(
                    text=self.tok.decode(ids, skip_special_tokens=True),
                    n_tokens=len(ids),
                    leak_tokens=self._leak_tokens(ids),
                )
        return outs

    def _leak_tokens(self, ids: list) -> int | None:
        for j in range(1, len(ids) + 1):
            if self.tok.decode(ids[:j]).rstrip().endswith("</leak>"):
                return j
        return None
