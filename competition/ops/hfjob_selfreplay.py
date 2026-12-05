"""The self-replay retrain as one resumable HF Job (Halo 1.3.0 image, one H200), run from the bundle root.

1. Self-distilled replay (voice_thinker.replay) over the published sft/train.jsonl, uploaded to the dataset repo as
   sft_selfreplay/train.jsonl (skipped once it is there).
2. python -m voice_thinker.train (SFT on that data, offline-GRPO sampling and rows, merge, offline GRPO, stack).

HF Jobs have no persistent disk, so every SYNC_S seconds and at the end the run state (the replay cache and
/tmp/voice-thinker without the 52 GB merged model) is uploaded to the private repo STATE; a resubmitted job restores
it first and every step resumes. Needs HF_TOKEN (the job secret).

    modal run ops/hf_jobs.py::submit_bundle --bundle <bundle> --name selfreplay --timeout 12h \
        --entry "python ops/hfjob_selfreplay.py"
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DATASET = "Slothful928/inkling2-voice-thinker"
STATE, PREFIX = "Slothful928/voice-thinker-runs", "state/selfreplay"
WORK, CACHE = Path("/tmp/voice-thinker"), Path("/tmp/replay-cache")
SYNC_S = 900
IGNORE = ["sft-merged/**"]


def log(msg: str) -> None:
    sys.stdout.write(f"PIPE {msg}\n")
    sys.stdout.flush()


def restore(api: HfApi) -> None:
    files = api.list_repo_files(STATE, repo_type="dataset")
    if not any(f.startswith(PREFIX + "/") for f in files):
        log("no saved state")
        return
    snap = Path(snapshot_download(STATE, repo_type="dataset", allow_patterns=[f"{PREFIX}/**"]))
    for name, dest in (("work", WORK), ("cache", CACHE)):
        src = snap / PREFIX / name
        if src.exists():
            shutil.copytree(src, dest, dirs_exist_ok=True)
    log("restored state")


def save(api: HfApi) -> None:
    for name, src in (("work", WORK), ("cache", CACHE)):
        if src.exists():
            api.upload_folder(
                repo_id=STATE,
                repo_type="dataset",
                folder_path=str(src),
                path_in_repo=f"{PREFIX}/{name}",
                ignore_patterns=IGNORE,
                commit_message=f"selfreplay state: {name}",
            )
    log("saved state")


def run(*cmd: str) -> None:
    log(" ".join(cmd))
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))


def main() -> None:
    api = HfApi()
    restore(api)
    stop = threading.Event()

    def sync() -> None:
        while not stop.wait(SYNC_S):
            try:
                save(api)
            except Exception as e:  # noqa: BLE001  a failed sync is retried at the next tick and at the end
                log(f"sync failed: {e}")

    threading.Thread(target=sync, daemon=True).start()
    try:
        if "sft_selfreplay/train.jsonl" not in api.list_repo_files(DATASET, repo_type="dataset"):
            src = hf_hub_download(DATASET, "sft/train.jsonl", repo_type="dataset")
            out = WORK / "sft_selfreplay.jsonl"
            run(sys.executable, "-m", "voice_thinker.replay", "--sft", src, "--out", str(out), "--cache", str(CACHE))
            api.upload_file(
                path_or_fileobj=str(out),
                path_in_repo="sft_selfreplay/train.jsonl",
                repo_id=DATASET,
                repo_type="dataset",
                commit_message="Self-distilled replay: the base model's own replies",
            )
            log("uploaded sft_selfreplay/train.jsonl")
        run(sys.executable, "-m", "voice_thinker.train")
    finally:
        stop.set()
        save(api)


if __name__ == "__main__":
    main()
