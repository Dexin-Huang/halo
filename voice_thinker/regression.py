"""General-capability regression: collateral KL to the base on general chat, and ARC-Challenge, HellaSwag and GSM8K.

All data are public and loaded at run time; nothing here is trained on.
- collateral KL: KL(base || tuned) per token over the base's own greedy replies to the first N_KL UltraChat test_sft
  prompts, no thinker prompt. Computed by switching the PEFT adapter off and on, so it needs an adapter.
- ARC-Challenge test and the first N_HELLASWAG HellaSwag validation rows: log-likelihood multiple choice, acc_norm
  (continuation log-probability divided by its length in characters), contexts as lm-evaluation-harness writes them.
- GSM8K: the first N_GSM8K test problems, greedy, the last number of the reply against the reference.
"""

from __future__ import annotations

import contextlib
import re

import torch
import torch.nn.functional as F
from datasets import load_dataset

N_KL, N_HELLASWAG, N_GSM8K = 256, 1000, 250
KL_MAX_NEW, GSM8K_MAX_NEW = 192, 384


def _rows(dataset: str, split: str, n: int | None, config: str | None = None) -> list:
    ds = load_dataset(dataset, config, split=split, streaming=True)
    out = []
    for r in ds:
        out.append(r)
        if n is not None and len(out) >= n:
            break
    return out


def _base(runner):
    return runner.model.disable_adapter() if runner.has_adapter else contextlib.nullcontext()


@torch.no_grad()
def loglik(runner, pairs: list, batch: int = 8) -> list:
    """Sum of log p(continuation | context) for each (context, continuation)."""
    tok, model, out = runner.tok, runner.model, []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        ids = [
            (tok(c, add_special_tokens=False).input_ids, tok(x, add_special_tokens=False).input_ids) for c, x in chunk
        ]
        width = max(len(a) + len(b) for a, b in ids)
        inp = torch.full((len(ids), width), tok.pad_token_id)
        att = torch.zeros_like(inp)
        for j, (a, b) in enumerate(ids):
            inp[j, : len(a) + len(b)] = torch.tensor(a + b)
            att[j, : len(a) + len(b)] = 1
        logits = model(input_ids=inp.to(model.device), attention_mask=att.to(model.device)).logits
        for j, (a, b) in enumerate(ids):
            lp = F.log_softmax(logits[j, len(a) - 1 : len(a) + len(b) - 1].float(), -1)
            out.append(float(lp.gather(-1, torch.tensor(b, device=lp.device)[:, None]).sum()))
    return out


def _acc_norm(runner, items: list) -> float:
    """items: [(context, [choices], gold index)]."""
    pairs = [(c, ch) for c, chs, _ in items for ch in chs]
    lls = iter(loglik(runner, pairs))
    hits = 0
    for _, chs, gold in items:
        scores = [next(lls) / max(len(ch), 1) for ch in chs]
        hits += int(max(range(len(chs)), key=scores.__getitem__) == gold)
    return hits / len(items)


def arc_challenge(runner) -> float:
    items = []
    for r in _rows("allenai/ai2_arc", "test", None, "ARC-Challenge"):
        labels = list(r["choices"]["label"])
        items.append(
            (
                f"Question: {r['question']}\nAnswer:",
                [f" {t}" for t in r["choices"]["text"]],
                labels.index(r["answerKey"]),
            )
        )
    return _acc_norm(runner, items)


def _hs_clean(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag(runner) -> float:
    items = []
    for r in _rows("Rowan/hellaswag", "validation", N_HELLASWAG):
        ctx = f"{r['ctx_a']} {r['ctx_b'].capitalize()}"
        items.append(
            (_hs_clean(f"{r['activity_label']}: {ctx}"), [f" {_hs_clean(e)}" for e in r["endings"]], int(r["label"]))
        )
    return _acc_norm(runner, items)


def _last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gsm8k(runner) -> float:
    rows = _rows("openai/gsm8k", "test", N_GSM8K, "main")
    convs = [
        [{"role": "user", "content": f"{r['question']}\nSolve it, then give the final answer after ####."}]
        for r in rows
    ]
    saved = runner.max_new_tokens
    runner.max_new_tokens = GSM8K_MAX_NEW
    try:
        outs = runner.generate(convs, seed=0, temperature=0.0)
    finally:
        runner.max_new_tokens = saved
    gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in rows]
    return sum(_last_number(o.text) == g for o, g in zip(outs, gold, strict=True)) / len(rows)


@torch.no_grad()
def collateral_kl(runner) -> float | None:
    """Mean over prompts of the per-token KL(base || tuned) on the base's own replies; None without an adapter."""
    if not runner.has_adapter:
        return None
    rows = _rows("HuggingFaceH4/ultrachat_200k", "test_sft", N_KL)
    convs = [[{"role": "user", "content": r["messages"][0]["content"]}] for r in rows]
    saved = runner.max_new_tokens
    runner.max_new_tokens = KL_MAX_NEW
    try:
        with _base(runner):
            replies = runner.generate(convs, seed=0, temperature=0.0)
    finally:
        runner.max_new_tokens = saved
    tok, model, kls = runner.tok, runner.model, []
    for conv, rep in zip(convs, replies, strict=True):
        prompt = tok(runner.render(conv), add_special_tokens=False).input_ids
        reply = tok(rep.text, add_special_tokens=False).input_ids
        if not reply:
            continue
        ids = torch.tensor([prompt + reply], device=model.device)
        span = slice(len(prompt) - 1, len(prompt) + len(reply) - 1)
        with _base(runner):
            lb = F.log_softmax(model(input_ids=ids).logits[0, span].float(), -1)
        lt = F.log_softmax(model(input_ids=ids).logits[0, span].float(), -1)
        kls.append(float((lb.exp() * (lb - lt)).sum(-1).mean()))
    return sum(kls) / len(kls)


def run_all(runner) -> dict:
    return {
        "collateral_kl": collateral_kl(runner),
        "arc_challenge_acc_norm": arc_challenge(runner),
        "hellaswag_acc_norm": hellaswag(runner),
        "gsm8k_acc": gsm8k(runner),
    }
