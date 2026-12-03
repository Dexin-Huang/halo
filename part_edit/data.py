"""Chat rows to padded batches with an assistant-token loss mask, rendered by the model's own chat template."""

from __future__ import annotations

import torch


def encode(tok, msgs: list, max_length: int, chat_kwargs: dict) -> tuple[list, list]:
    """(ids, assistant mask) from the template's generation markers, truncated to max_length."""
    enc = tok.apply_chat_template(msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                  **chat_kwargs)
    ids, mask = list(enc["input_ids"]), list(enc["assistant_masks"])
    return ids[:max_length], mask[:max_length]


def batches(tok, rows: list, batch_size: int, max_length: int, device, chat_kwargs: dict | None = None) -> list:
    """Right-padded batches of {"input_ids", "attention_mask", "loss_mask"}; rows are message lists."""
    chat_kwargs = chat_kwargs or {}
    enc = [encode(tok, m, max_length, chat_kwargs) for m in rows]
    out = []
    for i in range(0, len(enc), batch_size):
        chunk = enc[i:i + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        att = torch.zeros_like(ids)
        lm = torch.zeros_like(ids)
        for j, (x, m) in enumerate(chunk):
            ids[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
            lm[j, :len(m)] = torch.tensor(m)
        out.append(dict(input_ids=ids.to(device), attention_mask=att.to(device), loss_mask=lm.to(device)))
    return out
