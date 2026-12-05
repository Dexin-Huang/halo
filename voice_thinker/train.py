"""The released adapter's training, end to end, on one GPU (an H200): Halo SFT, offline-GRPO sampling and scoring, the
SFT merge, Halo offline GRPO, the stack of both LoRAs into one adapter over the base, then a short Halo SFT patch that
restores tool calling, stacked on top.

    python -m voice_thinker.train      (from the checkout root; every output under /tmp/voice-thinker)

Each step is skipped when its output exists, and the Halo stages resume from their newest checkpoint, so a restarted
host continues. The data come from the published dataset. The Halo stages run the recipes
examples/sft/inkling2/inkling2-mini-voice-thinker-lora.yaml,
examples/grpo/offline/inkling2/inkling2-mini-voice-thinker-offline-grpo.yaml and
examples/sft/inkling2/inkling2-mini-voice-thinker-toolpatch.yaml with their paths moved under /tmp/voice-thinker
(written beside each stage's output as <stage>-run.yaml). The final adapter is /tmp/voice-thinker/final.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

ROOT = Path("/tmp/voice-thinker")
DATASET = "Slothful928/inkling2-voice-thinker"
SFT = "examples/sft/inkling2/inkling2-mini-voice-thinker-lora.yaml"
GRPO = "examples/grpo/offline/inkling2/inkling2-mini-voice-thinker-offline-grpo.yaml"
PATCH = "examples/sft/inkling2/inkling2-mini-voice-thinker-toolpatch.yaml"
N_CALLS, K = 1000, 8


def run(*cmd: str) -> None:
    sys.stdout.write(f"TRAIN {' '.join(cmd)}\n")
    sys.stdout.flush()
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(cmd, check=True, env=env)


def newest(out: Path) -> Path | None:
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return ckpts[-1] if ckpts else None


def halo(method: str, recipe: str, out: Path, **paths: object) -> Path:
    """Run a Halo stage to completion (marked by out/DONE) from the recipe with its paths moved under ROOT, resuming
    from its newest checkpoint; its final checkpoint."""
    if not (out / "DONE").exists():
        out.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load(Path(recipe).read_text()) | {"output_dir": str(out)} | paths
        cfg_path = out.parent / f"{out.name}-run.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        resume = ["--resume_from_checkpoint=true"] if newest(out) else []
        exe = shutil.which("halo") or str(Path(sys.executable).parent / "halo")
        run(exe, "launch", method, str(cfg_path), "--", "--report_to=none", *resume)
        (out / "DONE").touch()
    return newest(out)


def main() -> None:
    sft = halo("sft", SFT, ROOT / "sft")
    grpo = ROOT / "grpo"
    grpo.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    if not (grpo / "samples.jsonl").exists():
        calls = hf_hub_download(DATASET, "calls/train.jsonl", repo_type="dataset")
        run(
            py,
            "-m",
            "voice_thinker.grpo_data",
            "sample",
            "--adapter",
            str(sft),
            "--items",
            calls,
            "--n-calls",
            str(N_CALLS),
            "--k",
            str(K),
            "--batch-size",
            "64",
            "--max-batch-tokens",
            "49152",
            "--out",
            str(grpo / "samples.jsonl"),
        )
    if not (grpo / "rows.jsonl").exists():
        calls = hf_hub_download(DATASET, "calls/train.jsonl", repo_type="dataset")
        run(
            py,
            "-m",
            "voice_thinker.grpo_data",
            "rows",
            "--items",
            calls,
            "--samples",
            str(grpo / "samples.jsonl"),
            "--out",
            str(grpo / "rows.jsonl"),
        )
    if not (grpo / "train" / "DONE").exists() and not (ROOT / "sft-merged" / "config.json").exists():
        merge(sft, ROOT / "sft-merged")
    second = halo(
        "grpo/offline",
        GRPO,
        grpo / "train",
        model_name_or_path=str(ROOT / "sft-merged"),
        dataset=[str(grpo / "rows.jsonl")],
    )
    stack(sft, second, ROOT / "adapter")
    if not (ROOT / "patch" / "DONE").exists() and not (ROOT / "merged" / "config.json").exists():
        merge(ROOT / "adapter", ROOT / "merged")
    patch = halo("sft", PATCH, ROOT / "patch", model_name_or_path=str(ROOT / "merged"))
    stack(ROOT / "adapter", patch, ROOT / "final")


def merge(adapter: Path, out: Path) -> None:
    run(
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter),
        "--output_dir",
        str(out),
    )


def stack(first: Path, second: Path, out: Path) -> None:
    run(
        sys.executable,
        "-m",
        "voice_thinker.stack_lora",
        "--first",
        str(first),
        "--second",
        str(second),
        "--out",
        str(out),
    )


if __name__ == "__main__":
    main()
