"""Collateral probe for an adapter: what it does to general chat, and whether scaling the adapter down buys
collateral back without losing the thinker.

For each adapter scale (the LoRA delta multiplied by s at inference), prints one PROBE line with collateral KL on
UltraChat (as voice_thinker.regression measures it), GSM8K (250, greedy) and the thinker metrics on the first
--dev-items dev calls (seed 0); one SPLIT line per scale that takes the same KL apart on the base's own greedy
replies: the mean per-token entropy of base and tuned, the tuned model's log-probability of the base's tokens, how
often the two agree on the top token, and the reverse KL(tuned || base). A tuned model that only sharpens the base's
choices shows agreement near 1, a higher log-probability of the base's tokens and a lower entropy; one that moves
to other tokens shows lower agreement. Then REPLY lines: the first --replies UltraChat prompts answered by the base
and by the adapter at each scale, no thinker prompt. Runs on any one-GPU host with the entry's environment.

    python ops/collateral_probe.py --adapter <dir> --dev <eval/dev.jsonl> [--scales 1.0 0.75 0.5]
"""

from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer

from voice_thinker import regression
from voice_thinker.evaluate import read_items, score
from voice_thinker.runner import Runner
from voice_thinker.similarity import Similarity

HEAD = (
    "thinker_score",
    "decision_ba",
    "early_draft_agreement",
    "leak_f1",
    "lead_time_share_1s",
    "format_validity",
    "spoken_style",
)


def set_scale(model, base_scaling: dict, s: float) -> None:
    for m, orig in base_scaling.items():
        for k, v in orig.items():
            m.scaling[k] = v * s


def emit(tag: str, obj: dict) -> None:
    sys.stdout.write(f"{tag} {json.dumps(obj)}\n")
    sys.stdout.flush()


@torch.no_grad()
def kl_split(runner, convs: list, replies: list) -> dict:
    """Per-token means over the base's greedy replies, averaged over prompts like regression.collateral_kl."""
    tok, model, rows = runner.tok, runner.model, []
    for conv, rep in zip(convs, replies, strict=True):
        prompt = tok(runner.render(conv), add_special_tokens=False).input_ids
        reply = tok(rep, add_special_tokens=False).input_ids
        if not reply:
            continue
        ids = torch.tensor([prompt + reply], device=model.device)
        span = slice(len(prompt) - 1, len(prompt) + len(reply) - 1)
        target = torch.tensor(reply, device=model.device)
        with model.disable_adapter():
            lb = F.log_softmax(model(input_ids=ids).logits[0, span].float(), -1)
        lt = F.log_softmax(model(input_ids=ids).logits[0, span].float(), -1)
        pb, pt = lb.exp(), lt.exp()
        rows.append(
            {
                "kl_base_tuned": float((pb * (lb - lt)).sum(-1).mean()),
                "kl_tuned_base": float((pt * (lt - lb)).sum(-1).mean()),
                "entropy_base": float(-(pb * lb).sum(-1).mean()),
                "entropy_tuned": float(-(pt * lt).sum(-1).mean()),
                "logp_base_tokens_base": float(lb.gather(-1, target[:, None]).mean()),
                "logp_base_tokens_tuned": float(lt.gather(-1, target[:, None]).mean()),
                "top1_agreement": float((lb.argmax(-1) == lt.argmax(-1)).float().mean()),
            }
        )
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--dev-items", type=int, default=700)
    ap.add_argument("--replies", type=int, default=32)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.75, 0.5])
    a = ap.parse_args()

    runner = Runner(a.model, a.adapter, batch_size=64, max_batch_tokens=49152)
    lora = {m: dict(m.scaling) for m in runner.model.modules() if isinstance(m, LoraLayer)}
    rows = regression._rows("HuggingFaceH4/ultrachat_200k", "test_sft", a.replies)
    convs = [[{"role": "user", "content": r["messages"][0]["content"]}] for r in rows]
    runner.max_new_tokens = regression.KL_MAX_NEW
    with runner.model.disable_adapter():
        replies = {"base": [o.text for o in runner.generate(convs, seed=0, temperature=0.0)]}
    items, sim = read_items(a.dev)[: a.dev_items], Similarity()
    for s in a.scales:
        set_scale(runner.model, lora, s)
        runner.max_new_tokens = regression.KL_MAX_NEW
        replies[str(s)] = [o.text for o in runner.generate(convs, seed=0, temperature=0.0)]
        runner.max_new_tokens = 96
        report, _ = score(runner, items, [0], 0.7, sim)
        emit(
            "PROBE",
            {
                "scale": s,
                "collateral_kl": regression.collateral_kl(runner),
                "gsm8k_acc": regression.gsm8k(runner),
                "dev_items": len(items),
                **{k: report["metrics"][k] for k in HEAD},
            },
        )
        emit("SPLIT", {"scale": s, **kl_split(runner, convs, replies["base"])})
    for i, r in enumerate(rows):
        emit("REPLY", {"i": i, "prompt": r["messages"][0]["content"][:300], **{k: v[i] for k, v in replies.items()}})


if __name__ == "__main__":
    main()
