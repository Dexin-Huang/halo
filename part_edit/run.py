"""One collateral-priced part edit, end to end, from a YAML config with --key=value overrides.

    halo launch part-edit examples/part_edit/inkling2/inkling2-mini-voice-thinker-o-proj.yaml --dial=0.01 --seed=1

Steps: load the model frozen; build task rows (thinker SFT rows) and general rows (UltraChat, disjoint from the SFT
replay and from the collateral eval); estimate G on general fit rows and a fresh G on general validation rows; then
R + 1 segments of: task gradient through the frozen suffix with the current part installed, alpha from the dial,
targets, local fit. Before evaluating, log the law's prediction of the final part's collateral; then measure task
loss and collateral on held-out rows, and export the part as a PEFT LoRA adapter. Everything lands in output_dir.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer

from voice_thinker.runner import load_model

from . import core
from .data import batches
from .export import save_adapter


@dataclass
class Config:
    model_name_or_path: str
    part: str  # module name of an nn.Linear outside any loop
    task_rows: str  # JSONL of SFT rows ({"messages": [...]})
    output_dir: str
    general_dataset: str = "HuggingFaceH4/ultrachat_200k"
    general_split: str = "train_sft"
    general_offset: int = 50_000  # past the SFT replay rows (the first ~6k)
    task_fit: int = 512
    task_val: int = 64
    general_fit: int = 512
    general_val: int = 64
    dial: float = 0.01  # predicted collateral of the target, nats/token
    refreshes: int = 3
    steps_per_segment: int = 500
    lr: float = 1e-4
    tokens_per_step: int = 8192
    max_length: int = 1024
    batch_size: int = 4
    seed: int = 0
    reasoning_effort: str = "none"
    adapter_rank: int = 0  # 0: the delta's full rank (exact export)
    dtype: str = "bfloat16"


def parse_config(argv: list) -> Config:
    if not argv:
        raise SystemExit("usage: part_edit.py CONFIG.yaml [--key=value ...]")
    raw = yaml.safe_load(Path(argv[0]).read_text())
    types = {f.name: f.type for f in fields(Config)}
    for arg in argv[1:]:
        if not arg.startswith("--") or "=" not in arg:
            raise SystemExit(f"overrides are --key=value, got {arg!r}")
        k, v = arg[2:].split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown key {k!r}")
        raw[k] = yaml.safe_load(v)
    unknown = set(raw) - set(types)
    if unknown:
        raise SystemExit(f"unknown keys {sorted(unknown)}")
    return Config(**raw)


def _general_rows(cfg: Config, n: int, offset: int) -> list:
    ds = load_dataset(cfg.general_dataset, split=cfg.general_split, streaming=True).skip(offset).take(n)
    return [r["messages"] for r in ds]


def _task_rows(cfg: Config) -> tuple[list, list]:
    """task_fit and task_val thinker calls from disjoint dialogues (a row id starts with its dialogue id), in a
    seeded random order of dialogues."""
    with open(cfg.task_rows) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_dialogue: dict = {}
    for r in rows:
        if r.get("call") in ("partial", "final"):
            by_dialogue.setdefault(r["id"].split("/")[0], []).append(r["messages"])
    names = sorted(by_dialogue)
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    fit: list = []
    val: list = []
    for i in order:
        if len(fit) < cfg.task_fit:
            fit += by_dialogue[names[i]]
        elif len(val) < cfg.task_val:
            val += by_dialogue[names[i]]
    if len(fit) < cfg.task_fit or len(val) < cfg.task_val:
        raise ValueError(f"{cfg.task_rows} holds too few thinker calls for {cfg.task_fit} + {cfg.task_val}")
    return fit[: cfg.task_fit], val[: cfg.task_val]


def run(cfg: Config) -> dict:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.jsonl", "a") as log_f:

        def log(**kw):
            log_f.write(json.dumps(dict(kw, t=round(time.time(), 1))) + "\n")
            log_f.flush()

        log(event="config", **asdict(cfg))
        torch.manual_seed(cfg.seed)
        tok = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
        model = load_model(cfg.model_name_or_path, cfg.dtype, "auto")
        model.eval().requires_grad_(False)
        dev = next(model.parameters()).device
        site = core.Site(model, cfg.part)
        kw = {"reasoning_effort": cfg.reasoning_effort} if cfg.reasoning_effort else {}
        task_fit, task_val = _task_rows(cfg)
        gen_rows = _general_rows(cfg, cfg.general_fit + cfg.general_val, cfg.general_offset)
        B = {
            "task_fit": batches(tok, task_fit, cfg.batch_size, cfg.max_length, dev, kw),
            "task_val": batches(tok, task_val, cfg.batch_size, cfg.max_length, dev, kw),
            "gen_fit": batches(tok, gen_rows[: cfg.general_fit], cfg.batch_size, cfg.max_length, dev, kw),
            "gen_val": batches(tok, gen_rows[cfg.general_fit :], cfg.batch_size, cfg.max_length, dev, kw),
        }

        _, cap = site.forward(B["task_fit"][0])
        if cap["calls"] != 1:
            raise RuntimeError(f"{cfg.part} ran {cap['calls']} times in one forward")

        metric = core.Metric.of(core.consumer_fisher(site, B["gen_fit"], seed=cfg.seed))
        fresh = core.Metric.of(core.consumer_fisher(site, B["gen_val"], seed=10_000 + cfg.seed))
        ev = torch.linalg.eigvalsh(metric.G)
        log(event="fisher", gamma=metric.gamma, mean_eig=float(ev.mean()), max_eig=float(ev[-1]), min_eig=float(ev[0]))

        part = core.trainable_copy(site.module)
        reference = core.trainable_copy(site.module).requires_grad_(False)  # the unedited part, same dtype path
        native_w = site.module.weight.detach().clone()

        def installed(x):
            return core.call(part, x)

        for seg in range(cfg.refreshes + 1):
            grads = core.task_gradient(site, B["task_fit"], replace=None if seg == 0 else installed)
            alpha = core.calibrate(grads, metric, cfg.dial)
            data = core.targets(grads, metric, alpha)
            del grads
            losses = core.fit(
                part, data, metric, cfg.steps_per_segment, cfg.lr, cfg.tokens_per_step, seed=cfg.seed * 100 + seg
            )
            log(event="segment", segment=seg, alpha=alpha, loss_first=losses[0], loss_last=losses[-1])
            del data

        gen_cached = []
        for b in B["gen_val"]:
            _, c = site.forward(b, keep=True)
            gen_cached.append((c["x"], core.valid_positions(b)))
        pred = {
            "moment_train": core.predicted_collateral(part, reference, gen_cached, metric),
            "moment_fresh": core.predicted_collateral(part, reference, gen_cached, fresh),
            "dial": cfg.dial,
        }
        log(event="prediction", **pred)  # written before the measurement below

        result = {
            "prediction": pred,
            "collateral": core.collateral(site, part, reference, B["gen_val"]),
            "task_loss_native": core.task_loss(site, reference, B["task_val"]),
            "task_loss_edited": core.task_loss(site, part, B["task_val"]),
        }
        result["task_gain"] = result["task_loss_native"] - result["task_loss_edited"]
        result["adapter"] = save_adapter(
            out / "adapter", cfg.part, native_w, part.weight.detach(), cfg.model_name_or_path, cfg.adapter_rank or None
        )
        log(event="result", **result)
        (out / "result.json").write_text(json.dumps(dict(config=asdict(cfg), **result), indent=2))
    return result


def main() -> None:
    sys.stdout.write(json.dumps(run(parse_config(sys.argv[1:]))) + "\n")


if __name__ == "__main__":
    main()
