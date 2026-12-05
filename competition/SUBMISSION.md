# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: <!-- to be decided by the team lead -->
- Team lead: @Dexin-Huang (Dexin Huang, dh3172@columbia.edu, Discord _slothful)
- Branch of the public fork that holds the final code: work

## What changed and why

A voice agent that waits for the user to stop talking before it starts thinking is slow. This entry post-trains
Inkling 2 Mini as the *thinker* of a full-duplex agent: it reads the live ASR transcript while the user is still
speaking and answers in a small protocol a speech model can voice at once (a leak tag for filler, then a draft reply
or a wait; at the end of the turn, commit the draft or revise it). The data are teacher dialogues expanded by a
deterministic program into labelled calls (`voice_thinker/`). Training runs on Halo: LoRA SFT, then Halo offline GRPO
on the SFT model's own samples scored by rule-based rewards and reply similarity; the two LoRAs are stacked into one
adapter over the base (`voice_thinker/stack_lora.py`). The only change to Halo's tree is the two recipes under
`examples/`.

## Result

Thinker score on the test split (mean of five protocol metrics, 0 to 1): base 0.6705, ours 0.7556. 5,379 calls from
120 held-out dialogues, seeds 0, 1 and 2, temperature 0.7, one H200, transformers `generate` in bf16.

| point | base | ours |
|---|---|---|
| format validity | 0.998 | 0.9997 |
| spoken style | 0.9851 | 0.9978 |
| leak-tag macro-F1 | 0.3864 | 0.4003 |
| commit/revise balanced accuracy | 0.5854 | 0.9182 |
| early-draft agreement | 0.3977 | 0.4622 |
| usable draft at least 1 s before the end | 0.1927 | 0.2605 |
| ARC-Challenge acc_norm | 0.6971 | 0.6911 |
| HellaSwag (1,000 rows) acc_norm | 0.66 | 0.676 |
| GSM8K (250 problems) | 0.896 | 0.872 |

Reports and training logs: `competition/results/`.

## How to reproduce

```bash
python -m voice_thinker.train
```

One H200. Training writes under `/tmp/voice-thinker`; the final adapter is `/tmp/voice-thinker/adapter`. The eval
command is in `finetune.eval_command`: `--adapter` scores an adapter, dropping it scores the base, `--seeds` picks the
seed.

## What it builds on

<!-- to be confirmed by the team lead -->

## Limits

Most of the gain is in commit/revise. Leak tags, early drafts and lead time improve only a little and miss the
targets set before training. GSM8K drops 2.4 points (about one standard error on 250 problems), and the adapter
changes general chat without the thinker prompt far more than intended (see `limitations` in the manifest). The
leak-position target was mis-specified: the empty tag alone is longer than its 8-token budget. Evaluated with
transformers `generate`, since the 1.3.0 vLLM image does not serve Inkling 2 Mini.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Dexin-Huang, 2026-12-03
