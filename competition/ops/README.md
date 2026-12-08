# Launchers as they ran

These are the scripts that ran the entry's jobs on partner platforms, kept as the record of what ran where. They
expect a planning checkout with this folder as `ops/`, the released data under `data/release/` and this repository's
`voice_thinker/` packed by `make_halo_src.sh`. The training and eval themselves are platform-free:
`python -m voice_thinker.train` and `python -m voice_thinker.evaluate` run on any one-GPU host.

| file | platform | what it ran |
|---|---|---|
| `modal_jobs.py` | Modal | one H200 per job, either in the Halo 1.3.0 image or in the off-image environment of `halo_env/` (`--venv`); outputs on the Volume `halo-runs` |
| `run_sft_modal.sh` | Modal | the first adapter's SFT, resumed from checkpoint-100 to the end (`sft_job.py`) |
| `run_grpo_modal.sh` | Modal | the first adapter's offline GRPO: sampling, scoring, merge and Halo `grpo/offline` (`grpo_job.py`) |
| `run_eval_modal.sh` | Modal | every eval of the first adapter (dev and the 3-seed test, base and adapter) |
| `hf_jobs.py` | Hugging Face Jobs | submits a code bundle to an H200 job in the Halo image; the HF token stays in a Modal secret and never reaches the local machine |
| `hfjob_selfreplay.py` | Hugging Face Jobs | the retrain end to end: self-distilled replay, then `voice_thinker.train`, with its state synced to a private dataset repo so a resubmitted job resumes |
| `hfjob_toolpatch.py` | Hugging Face Jobs | the tool-calling patch: tool replay and the patch mix, then `voice_thinker.train` (stage 3), and the dev checks |
| `collateral_probe.py` | Hugging Face Jobs | general-chat collateral: KL in both directions, entropies, top-token agreement, GSM8K and replies at several adapter scales |
| `general_probe.py` | Hugging Face Jobs | instruction following (IFEval) and tool calling (BFCL v3 simple), base against adapter |
| `hf_release.py`, `cards/` | Hugging Face | uploads of the dataset, adapter and writeup Space with their cards, and the step that made them public |

The teacher calls for data generation (OpenRouter) are in `voice_thinker/teacher.py`, `generate.py`, `verify.py` and
`fresh.py`.
