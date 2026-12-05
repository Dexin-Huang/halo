---
license: cc-by-4.0
language:
- en
pretty_name: Inkling voice thinker
size_categories:
- 100K<n<1M
task_categories:
- text-generation
tags:
- halo-competition
- voice-agent
- synthetic
configs:
- config_name: sft
  data_files: sft/train.jsonl
- config_name: sft_selfreplay
  data_files: sft_selfreplay/train.jsonl
- config_name: tool_replay
  data_files:
  - split: train
    path: tool_replay/train.jsonl
  - split: heldout
    path: tool_replay/heldout.jsonl
- config_name: patch
  data_files: patch/train.jsonl
- config_name: eval
  data_files:
  - split: dev
    path: eval/dev.jsonl
  - split: test
    path: eval/test.jsonl
  - split: test_t2
    path: eval/test_t2.jsonl
---

# Inkling voice thinker

Made for the **White Circle Halo Competition** (track `ft-inkling`, Thinking Machines: "Best Inkling post-training"),
to train and evaluate `thinkingmachines/Inkling-2-Mini` as the *thinker* of a full-duplex voice agent.

The thinker reads the user's speech as a live ASR transcript while they are still talking, and answers in a small
plain-text protocol a speech model can voice at once:

```text
partial transcript  ->  <leak kind="reacting|still_thinking|about_to_speak">optional filler</leak>
                        then <draft>spoken reply</draft>  or  <wait/>
finished turn       ->  <commit/>  or  <revise>spoken reply</revise>
```

## Files

| path | rows | what |
|---|---|---|
| `dialogues/{train,dev,test,test_t2}.jsonl` | 2,550 / 60 / 120 / 80 dialogues | teacher dialogues: 3–5 user turns written like ASR output, each annotated with the word where the reply is determined (`info`), emotional or surprising cues (`cues`), an optional late pivot with the reply that fits before it, and a reference spoken reply |
| `sft/train.jsonl` | 35,689 | SFT rows `{id, call, reasoning_effort, messages}`: 30,336 thinker calls (system, user, assistant) and 5,353 UltraChat first exchanges (general-chat replay, no thinker prompt) with UltraChat's reference answers |
| `sft_selfreplay/train.jsonl` | 34,903 | the rows the released adapter trained on: the same thinker calls, with each replay answer replaced by `thinkingmachines/Inkling-2-Mini`'s own greedy reply to the prompt (`voice_thinker/replay.py`); 4,567 replay rows kept, 786 dropped because the reply hit the 512-token cap |
| `calls/train.jsonl` | 115,859 | every expanded thinker call of the train dialogues with its label: the offline-GRPO prompt pool |
| `eval/{dev,test,test_t2}.jsonl` | 2,892 / 5,379 / 3,296 | eval calls with labels, read by `python -m voice_thinker.evaluate` |
| `grpo/samples.jsonl` | 1,000 | the released adapter's offline-GRPO samples: 8 completions per call from its SFT adapter (temperature 0.9), calls drawn from `calls/train.jsonl` (40% final calls, pivots first) |
| `grpo/rows.jsonl` | 966 | Halo offline-GRPO rows `{prompt, completions, rewards}` scored by `voice_thinker/rewards.py`; groups with equal rewards dropped |
| `grpo_first_run/{samples,rows}.jsonl` | 1,000 / 973 | the same for the first adapter, trained with UltraChat's reference answers as replay (superseded) |
| `tool_replay/train.jsonl` | | stage 3 tool-calling replay: the base model's own full turns (thinking message, then its calls) on `NousResearch/hermes-function-calling-v1` prompts that declare no function named in BFCL v3 (`voice_thinker/tool_replay.py`) |
| `tool_replay/heldout.jsonl` | 200 | held-out Hermes prompts with their reference calls, for the tool-call check |
| `patch/train.jsonl` | | the stage 3 patch set: every tool-replay row, as many voice-thinker rows and a fifth as many general-chat replay rows from `sft_selfreplay` |
| `stats.json` | | label counts per split |

Rows are expanded from the dialogues by a deterministic program (`voice_thinker/expand.py`, no model): partial
snapshots of each user turn with the leak label, `<wait/>` before the reply is determined and the reference (or
pre-pivot) reply after it, and a final call (`<commit/>`, or `<revise>` when a late pivot changes the reply).

## How it was made

- **Seeds** (situations, personas, topics only; no seed text is a training target): `allenai/soda` (CC BY 4.0),
  `google/Synthetic-Persona-Chat` (CC BY 4.0), `HuggingFaceTB/everyday-conversations-llama3.1-2k` (Apache-2.0).
  Train and eval seeds come from disjoint rows.
- **Teachers**: `openai/gpt-oss-120b` (Apache-2.0) on OpenRouter for train, dev and test; `Qwen/Qwen3-235B-A22B-Instruct-2507`
  (Apache-2.0) on OpenRouter for `test_t2`, a cross-teacher split that checks the model did not learn one teacher's
  style. A check pass by `gpt-oss-120b` over every split moved misplaced `info` marks and removed pivots that do not
  change the reply.
- **Replay**: first exchanges of `HuggingFaceH4/ultrachat_200k` `train_sft` (MIT).
- **Dedup**: MinHash at Jaccard 0.8 within train and between train and every eval split; no duplicates were found.

The generator, expander, checks and eval are in the competition fork under `voice_thinker/`; the generator takes a
fixed `--seed`, so fresh eval items can be made and scored the same way.

## Licence

CC BY 4.0, following the seed datasets. UltraChat replay rows are MIT. Teacher outputs come from Apache-2.0 open-weight
models.
