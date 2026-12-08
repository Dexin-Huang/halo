# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @Dexin-Huang (Dexin Huang, dh3172@columbia.edu, Discord _slothful)
- Branch of the public fork that holds the final code: work

## What changed and why

A voice agent that waits for the user to stop talking before it starts thinking is slow. This entry post-trains
Inkling 2 Mini as the *thinker* of a full-duplex agent: it reads the live ASR transcript while the user is still
speaking and answers in a small protocol a speech model can voice at once (a leak tag for filler, then a draft reply
or a wait; at the end of the turn, commit the draft or revise it). The data are teacher dialogues expanded by a
deterministic program into labelled calls, plus general-chat replay rows whose answers are the base model's own
replies (`voice_thinker/`). Training runs on Halo in three stages: LoRA SFT; Halo offline GRPO on the SFT model's own
samples scored by rule-based rewards and reply similarity; and a short SFT patch on the base model's own tool-calling
turns, because the first two stages had taught the model to stop calling tools. The LoRAs are stacked into one
adapter over the base (`voice_thinker/stack_lora.py`). The only change to Halo's tree is the three recipes under
`examples/`.

## Result

Thinker score on the test split (mean of five protocol metrics, 0 to 1): base 0.6705, ours 0.7476. 5,379 calls from
120 held-out dialogues, seeds 0, 1 and 2, temperature 0.7, one H200, transformers `generate` in bf16. This is a second
test of the split: the first scored the adapter before the tool-calling patch (0.7517), and both are reported.

| point | base | ours |
|---|---|---|
| format validity | 0.998 | 0.9996 |
| spoken style | 0.9851 | 0.9979 |
| leak-tag macro-F1 | 0.3864 | 0.3736 |
| commit/revise balanced accuracy | 0.5854 | 0.9253 |
| early-draft agreement | 0.3977 | 0.4414 |
| usable draft at least 1 s before the end (from word positions) | 0.1927 | 0.2672 |
| ARC-Challenge acc_norm | 0.6971 | 0.692 |
| HellaSwag (1,000 rows) acc_norm | 0.66 | 0.662 |
| GSM8K (250 problems) | 0.896 | 0.92 |
| IFEval (200 prompts) prompt-level strict | 0.7 | 0.685 |
| IFEval (200 prompts) prompt-level loose | 0.72 | 0.74 |
| BFCL v3 simple (200): answered with a tool call | 0.965 | 0.935 |
| BFCL v3 simple (200): correct call | 0.875 | 0.865 |

Reports and training logs: `competition/results/`. Fresh eval items of the same kind: `python -m voice_thinker.fresh`.

## How to reproduce

```bash
python -m voice_thinker.train
```

One H200. Training writes under `/tmp/voice-thinker`; the final adapter is `/tmp/voice-thinker/final`. The eval
command is in `finetune.eval_command`: `--adapter` scores an adapter, dropping it scores the base, `--seeds` picks the
seed.

## What it builds on

- `thinkingmachines/Inkling-2-Mini`, the base model.
- `openai/gpt-oss-120b` and `Qwen/Qwen3-235B-A22B-Instruct-2507` through OpenRouter, the teacher models of the
  synthetic dialogues.
- `allenai/soda`, `google/Synthetic-Persona-Chat` and `HuggingFaceTB/everyday-conversations-llama3.1-2k`, seed
  situations and personas; `HuggingFaceH4/ultrachat_200k`, prompts for general-chat replay;
  `NousResearch/hermes-function-calling-v1`, prompts for tool-calling replay.
- `sentence-transformers/all-MiniLM-L6-v2`, reply similarity in the rewards and metrics.
- `google/IFEval` with lm-evaluation-harness v0.4.8's checkers, BFCL v3, ARC-Challenge, HellaSwag and GSM8K, the
  general-ability checks.

Writeup and replay demo: https://huggingface.co/spaces/Slothful928/inkling2-voice-thinker-demo

## Limits

Most of the gain is in commit/revise. Leak tags, early drafts and lead time improve only a little and miss the
targets set before training; leak-tag F1 ends slightly below the base. The adapter's KL to the base on general chat
misses its pre-registered bar because the adapter is more certain of the base's own tokens, not because it writes
differently (see `limitations` in the manifest). IFEval and BFCL stay within 1.5 and 3 points of the base. The
leak-position target was mis-specified: the empty tag alone is longer than its 8-token budget. Evaluated with
transformers `generate`, since the 1.3.0 vLLM image does not serve Inkling 2 Mini.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Dexin-Huang, 2026-12-03
