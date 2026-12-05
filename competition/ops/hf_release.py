"""Upload the entry's dataset or adapter to a PRIVATE Hugging Face repo, without the HF token touching this machine.

The token lives in the Modal secret `huggingface`; a CPU Modal function creates the repo (private, never made public
here: that is the user's call) and uploads the files with the card. Nothing here prints the token.

    modal run ops/hf_release.py::dataset --release data/release --repo inkling2-voice-thinker
    modal run ops/hf_release.py::adapter --path <adapter dir> --repo inkling2-mini-voice-thinker-lora --card <card.md>
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-hf-release")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.8.0")
secret = modal.Secret.from_name("huggingface")
HERE = Path(__file__).resolve().parent
DATASET_FILES = (
    "sft/train.jsonl",
    "calls/train.jsonl",
    "eval/dev.jsonl",
    "eval/test.jsonl",
    "eval/test_t2.jsonl",
    "dialogues/train.jsonl",
    "dialogues/dev.jsonl",
    "dialogues/test.jsonl",
    "dialogues/test_t2.jsonl",
    "grpo/samples.jsonl",
    "grpo/rows.jsonl",
    "grpo_first_run/samples.jsonl",
    "grpo_first_run/rows.jsonl",
    "stats.json",
)


@app.function(image=image, secrets=[secret], timeout=1800)
def _upload(files: dict, repo: str, repo_type: str, message: str) -> dict:
    import io  # noqa: PLC0415
    import os  # noqa: PLC0415

    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

    tok = next(os.environ[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN") if os.environ.get(k))
    api = HfApi(token=tok)
    repo_id = f"{api.whoami()['name']}/{repo}"
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=io.BytesIO(b)) for p, b in files.items()]
    info = api.create_commit(repo_id, ops, commit_message=message, repo_type=repo_type)
    private = api.repo_info(repo_id, repo_type=repo_type).private
    return {"repo": repo_id, "commit": info.oid, "private": private, "files": sorted(files)}


@app.local_entrypoint()
def dataset(release: str, repo: str = "inkling2-voice-thinker", card: str = str(HERE / "cards" / "dataset.md")):
    import json  # noqa: PLC0415

    root = Path(release)
    files = {p: (root / p).read_bytes() for p in DATASET_FILES}
    files["README.md"] = Path(card).read_bytes()
    print(  # noqa: T201
        json.dumps(_upload.remote(files, repo, "dataset", "Voice-thinker data for the White Circle Halo Competition"))
    )


@app.local_entrypoint()
def adapter(path: str, repo: str, card: str):
    import json  # noqa: PLC0415

    root = Path(path)
    keep = ("adapter_config.json", "adapter_model.safetensors")
    files = {p: (root / p).read_bytes() for p in keep}
    files["README.md"] = Path(card).read_bytes()
    print(json.dumps(_upload.remote(files, repo, "model", "Voice-thinker LoRA for the White Circle Halo Competition")))  # noqa: T201
