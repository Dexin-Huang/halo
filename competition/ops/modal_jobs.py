"""Run a code bundle's entry command on one Modal H200 (the HF Jobs path's twin).

    modal run --detach ops/modal_jobs.py::run_bundle --bundle /tmp/gate.tar.gz --entry "python ops/gate_c.py" \
        --hours 2 [--venv]

Without --venv the entry runs inside the Halo 1.3.0 Hopper image; with --venv it runs in the off-image Halo
environment of ops/halo_env (Python 3.12, torch 2.11 cu128, Halo's locked deps), the one the Vast jobs use, with
`python` on its PATH. The bundle unpacks to /tmp/code and the entry runs there with HF_TOKEN from the Modal secret
`huggingface`; the HF cache and outputs (/vol/out) live on the Volume `halo-runs`, so a rerun skips the model
download and reuses whatever the entry kept there. Output streams to the Modal app log; `modal app logs <app>` reads
it back, and `modal volume get halo-runs out/<name>` fetches results.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import modal

ENV = {"HF_HOME": "/vol/hf", "HALO_IN_CONTAINER": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
REQUIREMENTS = Path(__file__).parent / "halo_env" / "requirements.txt"

app = modal.App("halo-voice-thinker")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(ENV)
venv_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # requirements.txt pins one package by git revision
    .pip_install("torch==2.11.*", "torchvision==0.26.*", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(REQUIREMENTS), extra_options="--no-deps")
    .env(ENV)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
GPU_KW = {
    "gpu": "H200",
    "volumes": {"/vol": volume},
    "secrets": [modal.Secret.from_name("huggingface")],
    "timeout": 24 * 3600,
}


def _entry(bundle: bytes, entry: str) -> int:
    os.makedirs("/tmp/code", exist_ok=True)
    os.makedirs("/vol/hf", exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall("/tmp/code")
    rc = subprocess.run(["bash", "-lc", entry], cwd="/tmp/code").returncode
    volume.commit()
    return rc


@app.function(image=image, **GPU_KW)
def _run(bundle: bytes, entry: str) -> int:
    return _entry(bundle, entry)


@app.function(image=venv_image, **GPU_KW)
def _run_venv(bundle: bytes, entry: str) -> int:
    return _entry(bundle, entry)


@app.local_entrypoint()
def run_bundle(bundle: str, entry: str, hours: float = 2.0, venv: bool = False):
    fn = _run_venv if venv else _run
    rc = fn.with_options(timeout=int(hours * 3600)).remote(Path(bundle).read_bytes(), entry)
    print(f"exit code {rc}")  # noqa: T201
