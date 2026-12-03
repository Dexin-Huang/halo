"""Chat rows to padded batches with an assistant-token loss mask, rendered by the model's own chat template."""

from __future__ import annotations

import torch


def encode(tok, msgs: list, max_length: int, chat_kwargs: dict) -> tuple[list, list]:
    """(ids, mask of the last assistant message's tokens), keeping the last max_length tokens.

    The mask is the part of the full rendering past the rendering without the last message, which must be its
    prefix. (Inkling 2's tokenizer returns an all-zero assistant mask from the template's generation markers.)"""
    if msgs[-1]["role"] != "assistant":
        raise ValueError("a row ends with the assistant message it trains")
    full = tok(tok.apply_chat_template(msgs, tokenize=False, **chat_kwargs), add_special_tokens=False).input_ids
    head = tok(tok.apply_chat_template(msgs[:-1], tokenize=False, **chat_kwargs), add_special_tokens=False).input_ids
    if full[: len(head)] != head:
        raise ValueError("the rendering without the last message is not a prefix of the full rendering")
    mask = [0] * len(head) + [1] * (len(full) - len(head))
    return full[-max_length:], mask[-max_length:]


def batches(tok, rows: list, batch_size: int, max_length: int, device, chat_kwargs: dict | None = None) -> list:
    """Right-padded batches of {"input_ids", "attention_mask", "loss_mask"}; rows are message lists."""
    chat_kwargs = chat_kwargs or {}
    enc = [encode(tok, m, max_length, chat_kwargs) for m in rows]
    out = []
    for i in range(0, len(enc), batch_size):
        chunk = enc[i : i + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        att = torch.zeros_like(ids)
        lm = torch.zeros_like(ids)
        for j, (x, m) in enumerate(chunk):
            ids[j, : len(x)] = torch.tensor(x)
            att[j, : len(x)] = 1
            lm[j, : len(m)] = torch.tensor(m)
        out.append({"input_ids": ids.to(device), "attention_mask": att.to(device), "loss_mask": lm.to(device)})
    return out
