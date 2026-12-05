"""SFT of Inkling-2-Mini with Halo on any single GPU host: the entry's recipe with the data path, output directory and
length overrides, launched with `halo launch sft` from the Halo source root. When the output directory already holds a
checkpoint-N, the run sets resume_from_checkpoint: true and Halo continues from the newest complete one.

    python ops/sft_job.py --halo-root . --data /path/train.jsonl --out /path/ckpt/sft [--epochs 1] [--max-steps -1]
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

RECIPE = "examples/sft/inkling2/inkling2-mini-voice-thinker-lora.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--halo-root", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=25)
    a = ap.parse_args()

    root = a.halo_root.resolve()
    cfg = yaml.safe_load((root / RECIPE).read_text())
    out = a.out.resolve()
    cfg.update(
        dataset=[str(a.data.resolve())],
        output_dir=str(out),
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        save_steps=a.save_steps,
        eval_steps=a.save_steps,
        save_total_limit=2,
        resume_from_checkpoint=any(out.glob("checkpoint-*")),
    )
    cfg_path = a.out.resolve().parent / "sft-run.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    halo = Path(sys.executable).parent / "halo"
    t = time.time()
    rc = subprocess.run(
        [str(halo), "launch", "sft", str(cfg_path), "--", "--report_to=none"],
        cwd=root,
        env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"),
    ).returncode
    print("JOB " + json.dumps({"step": "train", "rc": rc, "minutes": round((time.time() - t) / 60, 1)}), flush=True)  # noqa: T201
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
