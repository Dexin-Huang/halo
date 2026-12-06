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

The thinker behaviour is meant for the voice-thinker system prompt (`voice_thinker/protocol.py` in the competition
fork).

## Training (Halo)

`python -m voice_thinker.train` runs every step on one H200:

1. **SFT**: `examples/sft/inkling2/inkling2-mini-voice-thinker-lora.yaml`, one epoch over 34,903 rows: 30,336 thinker
   calls from 2,550 teacher dialogues and 4,567 general-chat replay rows whose answers are the base model's own greedy
   replies to UltraChat prompts (`voice_thinker/replay.py`). LoRA r 32 on the text tower's attention.
2. **Offline GRPO**: 1,000 train calls × 8 samples from the SFT model, scored by rule-based rewards plus reply
   similarity (`voice_thinker/rewards.py`, no LLM judge);
   `examples/grpo/offline/inkling2/inkling2-mini-voice-thinker-offline-grpo.yaml` (DAPO loss, KL 0.05), a second
   LoRA on the SFT model merged into the base, 459 steps.
3. The two LoRAs are stacked into one rank-64 adapter over the base (`voice_thinker/stack_lora.py`; exact up to the
   bf16 rounding of the merged model).
4. **Tool-calling patch**: stages 1 and 2 train every assistant turn as plain text, so that adapter stopped calling
   tools (BFCL simple: 4% of prompts against the base's 96.5%). A short SFT on the stage 1+2 model merged into the
   base restores it: `examples/sft/inkling2/inkling2-mini-voice-thinker-toolpatch.yaml`, 52 steps at lr 3e-5 over
   1,057 of the base model's own tool-calling turns (`voice_thinker/tool_replay.py`, Hermes function-calling prompts
   that declare no BFCL function), as many voice-thinker rows and 211 chat replay rows. Stacked on top, this is the
   rank-96 adapter here.

Data: [`Slothful928/inkling2-voice-thinker`](https://huggingface.co/datasets/Slothful928/inkling2-voice-thinker)
(`sft_selfreplay` and `patch` configs).

## Results (test split; 3 seeds; 5,379 calls from 120 held-out dialogues)

This is the second test of the test split: the first scored the adapter before the tool-calling patch (thinker score
0.752), and the patch was made after it, so both are reported.

| metric | base | this adapter |
|---|---|---|
| thinker score (mean of the five below) | 0.671 [0.661, 0.679] | 0.748 [0.739, 0.756] |
| format validity | 0.998 | 1.000 |
| spoken style | 0.985 | 0.998 |
| leak-tag macro-F1 | 0.386 | 0.374 |
| commit/revise balanced accuracy | 0.585 | 0.925 |
| early-draft agreement | 0.398 | 0.441 |
| share of stable turns with a usable draft ≥ 1 s before the end (from word positions) | 0.193 | 0.267 |
| GSM8K (250, greedy) | 0.896 | 0.920 |
| ARC-Challenge acc_norm | 0.697 | 0.692 |
| HellaSwag (1k) acc_norm | 0.660 | 0.662 |
| IFEval (first 200) prompt-level strict / loose | 0.700 / 0.720 | 0.685 / 0.740 |
| BFCL v3 simple (first 200): calls a tool / correct call | 0.965 / 0.875 | 0.935 / 0.865 |
| KL(base ‖ adapter) on UltraChat replies of the base, no thinker prompt | — | 0.59 nats/token |

Brackets: 95% bootstrap intervals over dialogues. Eval: `python -m voice_thinker.evaluate --adapter <this repo>
--items hf://datasets/Slothful928/inkling2-voice-thinker/eval/test.jsonl --seeds 0 --regression --out report.json`;
IFEval and BFCL with `competition/ops/general_probe.py` in the fork.

## Limits

- The gain is mostly in deciding, at the end of a turn, whether the draft still fits (commit/revise). Leak tags,
  early drafts and lead time improve only a little and stay far from the targets set before training; leak-tag F1 is
  slightly below the base.
- The KL above is high because the adapter is more certain of the base's own tokens (before the patch it picked the
  base's top token 94% of the time, at a lower entropy), not because it writes differently; the reverse KL was 0.19.
  Our pre-registered bar of 0.05 on this KL was missed.
- Evaluated with transformers `generate`; the competition's 1.3.0 vLLM image does not serve Inkling 2 Mini.
