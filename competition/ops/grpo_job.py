"""Offline GRPO of the voice thinker on any single GPU host, resumable step by step: sample K completions per call from
the SFT adapter, score them into Halo's offline rows, merge the SFT adapter into the base, and train a new LoRA with
`halo launch grpo/offline` on the merged model. Finished steps are kept in --out (the broker's checkpoint store) and
skipped on a restarted host, and training resumes from its newest checkpoint-N; the merged model is rebuilt unless
--merged already holds it (it is 52 GB).

    python ops/grpo_job.py --halo-root . --adapter /path/sft-adapter --calls /path/calls/train.jsonl \
        --out /path/ckpt/grpo [--n-calls 1000] [--k 8]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

RECIPE = "examples/grpo/offline/inkling2/inkling2-mini-voice-thinker-offline-grpo.yaml"


def run(cmd: list, cwd: Path, step: str) -> None:
    t = time.time()
    rc = subprocess.run(
        cmd, cwd=cwd, env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    ).returncode
    print("JOB " + json.dumps({"step": step, "rc": rc, "minutes": round((time.time() - t) / 60, 1)}), flush=True)  # noqa: T201
    if rc:
        raise SystemExit(rc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--halo-root", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--calls", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merged", type=Path, default=Path("/workspace/sft-merged"))
    ap.add_argument("--n-calls", type=int, default=1000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-batch-tokens", type=int, default=49152, help="padded prompt tokens per batch (H200)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument(
        "--eval-steps",
        type=int,
        default=100,
        help="held-out eval cadence; one eval of the 5% split takes about 12 min on an H200",
    )
    a = ap.parse_args()

    root, out = a.halo_root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    samples, rows = out / "samples.jsonl", out / "rows.jsonl"
    if not samples.exists():
        run(
            [
                py,
                "-m",
                "voice_thinker.grpo_data",
                "sample",
                "--adapter",
                str(a.adapter.resolve()),
                "--items",
                str(a.calls.resolve()),
                "--n-calls",
                str(a.n_calls),
                "--k",
                str(a.k),
                "--batch-size",
                str(a.batch_size),
                "--max-batch-tokens",
                str(a.max_batch_tokens),
                "--out",
                str(samples),
            ],
            root,
            "sample",
        )
    if not rows.exists():
        run(
            [
                py,
                "-m",
                "voice_thinker.grpo_data",
                "rows",
                "--items",
                str(a.calls.resolve()),
                "--samples",
                str(samples),
                "--out",
                str(rows),
            ],
            root,
            "rows",
        )
    if not (a.merged / "config.json").exists():
        run(
            [
                py,
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(a.adapter.resolve()),
                "--output_dir",
                str(a.merged),
            ],
            root,
            "merge",
        )
    cfg = yaml.safe_load((root / RECIPE).read_text())
    train = out / "train"
    cfg.update(
        model_name_or_path=str(a.merged),
        dataset=[str(rows)],
        output_dir=str(train),
        max_steps=a.max_steps,
        save_steps=a.save_steps,
        eval_steps=a.eval_steps,
        save_total_limit=2,
        resume_from_checkpoint=any(train.glob("checkpoint-*")),
    )
    cfg_path = out / "grpo-run.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    run(
        [str(Path(py).parent / "halo"), "launch", "grpo/offline", str(cfg_path), "--", "--report_to=none"],
        root,
        "train",
    )


if __name__ == "__main__":
    main()
