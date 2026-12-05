---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
tags:
- halo-competition
- voice-agent
- lora
datasets:
- Slothful928/inkling2-voice-thinker
---

# Inkling 2 Mini voice thinker (LoRA)

Made for the **White Circle Halo Competition** (track `ft-inkling`). A LoRA adapter for `thinkingmachines/Inkling-2-Mini`
that makes it the *thinker* of a full-duplex voice agent: it reads the user's speech as a live ASR transcript while
they are still talking and answers in a small protocol a speech model can voice at once.

```text
partial transcript  ->  <leak kind="reacting|still_thinking|about_to_speak">optional filler</leak>
                        then <draft>spoken reply</draft>  or  <wait/>
finished turn       ->  <commit/>  or  <revise>spoken reply</revise>
```

The thinker behaviour is meant for the voice-thinker system prompt (in `voice_thinker/protocol.py` of the
competition fork). Without it the adapter still changes general chat: see "Limits".

## Training (Halo)

1. **SFT**: `examples/sft/inkling2/inkling2-mini-voice-thinker-lora.yaml`, one epoch over 35,689 rows (30,336 thinker
   calls from 2,550 teacher dialogues, 5,353 UltraChat first exchanges as replay), LoRA r 32 on the attention
   projections, one H200.
2. **Offline GRPO**: 1,000 train calls × 8 samples from the SFT model, scored by rule-based rewards plus reply
   similarity (`voice_thinker/rewards.py`, no LLM judge); 973 informative groups;
   `examples/grpo/offline/inkling2/inkling2-mini-voice-thinker-offline-grpo.yaml` (DAPO loss, KL 0.05), a second
   LoRA on the SFT model merged into the base, 462 steps.
3. The two LoRAs are stacked into this one rank-64 adapter over the base (`voice_thinker/stack_lora.py`; exact up to
   the bf16 rounding of the merged model).

Data: [`Slothful928/inkling2-voice-thinker`](https://huggingface.co/datasets/Slothful928/inkling2-voice-thinker).

## Results (test split, scored once; 3 seeds; 5,379 calls from 120 held-out dialogues)

| metric | base | this adapter |
|---|---|---|
| thinker score (mean of the five below) | 0.671 [0.661, 0.679] | 0.756 [0.748, 0.764] |
| format validity | 0.998 | 1.000 |
| spoken style | 0.985 | 0.998 |
| leak-tag macro-F1 | 0.386 | 0.400 |
| commit/revise balanced accuracy | 0.585 | 0.918 |
| early-draft agreement | 0.398 | 0.462 |
| share of stable turns with a usable draft ≥ 1 s before the end | 0.193 | 0.261 |
| ARC-Challenge acc_norm | 0.697 | 0.691 |
| HellaSwag (1k) acc_norm | 0.660 | 0.676 |
| GSM8K (250, greedy) | 0.896 | 0.872 |
| collateral KL to the base on UltraChat, no thinker prompt | — | 0.481 nats/token |

Brackets: 95% bootstrap intervals over dialogues. Eval: `python -m voice_thinker.evaluate --adapter <this repo>
--items hf://datasets/Slothful928/inkling2-voice-thinker/eval/test.jsonl --seeds 0 1 2 --regression --out report.json`.

## Limits

- The gain is mostly in deciding, at the end of a turn, whether the draft still fits (commit/revise). Leak tags,
  early drafts and lead time improve only a little and stay far from the targets set before training.
- General chat changes a lot (collateral KL 0.48 nats/token, against a pre-registered bar of 0.05), and GSM8K drops
  2.4 points (about one standard error on 250 problems).
- Evaluated with transformers `generate`; vLLM in the competition's 1.3.0 image does not serve Inkling 2 Mini.
