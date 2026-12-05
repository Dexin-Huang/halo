"""Submit and watch a Hugging Face Job without the HF token touching this machine.

The token lives in the Modal secret `huggingface`; a small CPU Modal function uploads the bundle to a private dataset
repo, submits the job with the token as a job secret, and reads status and logs back. Nothing here prints the token.

    modal run ops/hf_jobs.py::submit_bundle --bundle /tmp/smoke.tar.gz --flavor h200 --timeout 55m
    modal run ops/hf_jobs.py::watch --job-id <id>
"""

from __future__ import annotations

import modal

app = modal.App("halo-hf-jobs")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.8.0")
secret = modal.Secret.from_name("huggingface")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUNDLE_REPO = "voice-thinker-runs"  # private dataset repo under the token's user


def _token() -> str:
    import os  # noqa: PLC0415

    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    raise RuntimeError("the huggingface secret holds no HF_TOKEN")


@app.function(image=image, secrets=[secret], timeout=900)
def _submit(bundle: bytes, name: str, flavor: str, timeout: str, entry: str) -> dict:
    import io  # noqa: PLC0415

    from huggingface_hub import HfApi, run_job  # noqa: PLC0415

    tok = _token()
    api = HfApi(token=tok)
    user = api.whoami()["name"]
    repo = f"{user}/{BUNDLE_REPO}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    path = f"bundles/{name}.tar.gz"
    commit = api.upload_file(
        path_or_fileobj=io.BytesIO(bundle), path_in_repo=path, repo_id=repo, repo_type="dataset"
    ).oid
    # `hf download` sometimes refused a fresh upload ("missing X-Repo-Commit"); fetch the pinned commit's file over
    # plain HTTPS instead, with retries.
    url = f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{path}"
    script = (
        f'for i in 1 2 3 4 5 6; do curl -fsSL -H "Authorization: Bearer $HF_TOKEN" {url} -o /tmp/bundle.tgz '
        f"&& break; sleep 15; done; set -e; mkdir -p /tmp/code && tar xzf /tmp/bundle.tgz -C /tmp/code && "
        f"cd /tmp/code && {entry}"
    )
    job = run_job(
        image=HALO_IMAGE,
        command=["bash", "-lc", script],
        flavor=flavor,
        timeout=timeout,
        token=tok,
        secrets={"HF_TOKEN": tok},
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_IN_CONTAINER": "1"},
    )
    return {"user": user, "job_id": job.id, "url": job.url, "bundle": f"{repo}/{path}"}


@app.function(image=image, secrets=[secret], timeout=300)
def _watch(job_id: str, tail: int) -> dict:
    from huggingface_hub import fetch_job_logs, inspect_job  # noqa: PLC0415

    tok = _token()
    info = inspect_job(job_id=job_id, token=tok)
    logs = []
    if info.status.stage not in ("QUEUED",):
        logs = list(fetch_job_logs(job_id=job_id, token=tok))
    return {
        "stage": str(info.status.stage),
        "message": info.status.message,
        "created": str(info.created_at),
        "flavor": str(info.flavor),
        "lines": len(logs),
        "smoke": [x for x in logs if x.startswith("SMOKE ")],
        "tail": logs[-tail:],
    }


@app.function(image=image, secrets=[secret], timeout=300)
def _inspect(job_id: str) -> str:
    """The raw job record: status, message, timestamps, flavor, timeout."""
    from huggingface_hub import inspect_job  # noqa: PLC0415

    info = inspect_job(job_id=job_id, token=_token())
    fields = {k: v for k, v in vars(info).items() if k not in ("command", "secrets", "environment")}
    return repr(fields)


@app.local_entrypoint()
def inspect(job_id: str):
    print(_inspect.remote(job_id))  # noqa: T201


RATE_PER_HOUR = {"h200": 5.00, "cpu-basic": 0.0}  # HF Jobs list prices (USD per hour), billed per minute


@app.function(image=image, secrets=[secret], timeout=300)
def _ledger() -> list:
    """Every job of the token's user with its billed minutes (started to finished, or to now) and list-price cost."""
    import datetime  # noqa: PLC0415
    import math  # noqa: PLC0415

    from huggingface_hub import list_jobs  # noqa: PLC0415

    now = datetime.datetime.now(datetime.UTC)
    rows = []
    for j in list_jobs(token=_token()):
        start = getattr(j, "started_at", None)
        end = getattr(j, "finished_at", None) or now
        minutes = math.ceil((end - start).total_seconds() / 60) if start else 0
        flavor = str(j.flavor)
        rows.append(
            {
                "id": j.id,
                "flavor": flavor,
                "stage": str(j.status.stage),
                "started": str(start),
                "minutes": minutes,
                "usd": round(minutes / 60 * RATE_PER_HOUR.get(flavor, float("nan")), 2),
            }
        )
    return rows


@app.local_entrypoint()
def ledger():
    import json  # noqa: PLC0415

    rows = _ledger.remote()
    for r in rows:
        print(json.dumps(r))  # noqa: T201
    print(json.dumps({"total_usd": round(sum(r["usd"] for r in rows), 2), "jobs": len(rows)}))  # noqa: T201


@app.local_entrypoint()
def submit_bundle(
    bundle: str,
    name: str = "smoke",
    flavor: str = "h200",
    timeout: str = "55m",
    entry: str = "python ops/gpu_smoke.py",
):
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    print(json.dumps(_submit.remote(Path(bundle).read_bytes(), name, flavor, timeout, entry)))  # noqa: T201


@app.local_entrypoint()
def watch(job_id: str, tail: int = 40):
    import json  # noqa: PLC0415

    print(json.dumps(_watch.remote(job_id, tail), indent=1))  # noqa: T201


@app.function(image=image, secrets=[secret], timeout=120)
def _check() -> dict:
    """The token's user, role, scopes for jobs, and whether it can bill an org; no secret leaves the function."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    w = HfApi(token=_token()).whoami()
    tok = w.get("auth", {}).get("accessToken", {})
    scoped = tok.get("fineGrained", {}).get("scoped", [])
    return {
        "user": w.get("name"),
        "plan": w.get("plan") or w.get("isPro"),
        "role": tok.get("role"),
        "job_scopes": [s for x in scoped for s in x.get("permissions", []) if "job" in s],
        "orgs": [o.get("name") for o in w.get("orgs", [])],
        "can_pay": w.get("canPay"),
    }


@app.local_entrypoint()
def check():
    import json  # noqa: PLC0415

    print(json.dumps(_check.remote()))  # noqa: T201
