"""The tool-calling patch as one resumable HF Job (Halo 1.3.0 image, one H200), run from the bundle root after the
self-replay retrain (hfjob_selfreplay.py), whose synced state it restores.

1. Tool replay (voice_thinker.tool_replay build) and the patch mix (tool_replay mix), uploaded to the dataset repo as
   tool_replay/{train,heldout}.jsonl and patch/train.jsonl (skipped once there).
2. python -m voice_thinker.train, which finds stages 1 and 2 done and runs the patch: merge, Halo SFT, stack.
3. Dev checks of the patched adapter, printed as tagged lines: the thinker eval on dev with the regression set
   (DEVREPORT), the held-out tool check against the base (TOOLCHECK), IFEval-200 against the base (GENERAL), and the
   held-out tool check of the first adapter (TOOLCHECK_FIRST).

    modal run ops/hf_jobs.py::submit_bundle --bundle <bundle> --name toolpatch --timeout 4h \
        --entry "pip install -q nltk langdetect immutabledict && python ops/hfjob_toolpatch.py"
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import hfjob_selfreplay as job
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

FIRST_ADAPTER = ("Slothful928/inkling2-mini-voice-thinker-lora", "871ab480e9fcfc16adc0a92784a6d5bffe4eb465")
job.IGNORE = ["sft-merged/**", "merged/**"]


def tagged(tag: str, path: Path) -> None:
    sys.stdout.write(f"{tag} {json.dumps(json.loads(path.read_text()))}\n")
    sys.stdout.flush()


def main() -> None:
    api = HfApi()
    job.restore(api)
    stop = threading.Event()

    def sync() -> None:
        while not stop.wait(job.SYNC_S):
            try:
                job.save(api)
            except Exception as e:  # noqa: BLE001  a failed sync is retried at the next tick and at the end
                job.log(f"sync failed: {e}")

    threading.Thread(target=sync, daemon=True).start()
    py, tr = sys.executable, job.WORK / "tool_replay"
    try:
        files = api.list_repo_files(job.DATASET, repo_type="dataset")
        if "patch/train.jsonl" not in files:
            if not (tr / "train.jsonl").exists():
                job.run(py, "-m", "voice_thinker.tool_replay", "build", "--out", str(tr))
            sft = hf_hub_download(job.DATASET, "sft_selfreplay/train.jsonl", repo_type="dataset")
            job.run(
                py,
                "-m",
                "voice_thinker.tool_replay",
                "mix",
                "--tool-rows",
                str(tr / "train.jsonl"),
                "--sft",
                sft,
                "--out",
                str(job.WORK / "patch.jsonl"),
            )
            for local, remote in (
                (tr / "train.jsonl", "tool_replay/train.jsonl"),
                (tr / "heldout.jsonl", "tool_replay/heldout.jsonl"),
                (job.WORK / "patch.jsonl", "patch/train.jsonl"),
            ):
                api.upload_file(
                    path_or_fileobj=str(local),
                    path_in_repo=remote,
                    repo_id=job.DATASET,
                    repo_type="dataset",
                    commit_message="Tool-calling patch data",
                )
            job.log("uploaded tool_replay and patch data")
        heldout = hf_hub_download(job.DATASET, "tool_replay/heldout.jsonl", repo_type="dataset")
        job.run(py, "-m", "voice_thinker.train")
        final, dev = job.WORK / "final", job.WORK / "dev.json"
        if not dev.exists():
            items = hf_hub_download(job.DATASET, "eval/dev.jsonl", repo_type="dataset")
            job.run(
                py,
                "-m",
                "voice_thinker.evaluate",
                "--adapter",
                str(final),
                "--items",
                items,
                "--seeds",
                "0",
                "--batch-size",
                "64",
                "--max-batch-tokens",
                "49152",
                "--regression",
                "--out",
                str(dev),
            )
        tagged("DEVREPORT", dev)
        job.run(py, "-m", "voice_thinker.tool_replay", "check", "--adapter", str(final), "--items", heldout)
        job.run(py, "ops/general_probe.py", "--adapter", str(final), "--ifeval", "200", "--tools", "0")
        first = snapshot_download(FIRST_ADAPTER[0], revision=FIRST_ADAPTER[1], local_dir="/tmp/first-adapter")
        job.log("TOOLCHECK_FIRST follows")
        job.run(py, "-m", "voice_thinker.tool_replay", "check", "--adapter", first, "--items", heldout)
    finally:
        stop.set()
        job.save(api)


if __name__ == "__main__":
    main()
