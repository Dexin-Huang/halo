"""Stack two LoRA adapters trained in sequence into one adapter over the original base.

Offline GRPO trains a second LoRA on the SFT model merged into the base, so the release would otherwise be two
adapters. Two LoRAs on the same modules sum: W + s1 B1 A1 + s2 B2 A2 equals one LoRA of rank r1 + r2 with
A = [A1; A2] and B = [s1/s B1, s2/s B2], where s is the stacked adapter's scale (alpha / rank). Exact up to the bf16
rounding of the merged model the second adapter trained on.

    python -m voice_thinker.stack_lora --first SFT_ADAPTER --second GRPO_ADAPTER --out STACKED_ADAPTER
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"
SAME = ("target_modules", "use_rslora", "use_dora", "bias", "modules_to_save")


def scale(cfg: dict) -> float:
    return cfg["lora_alpha"] / cfg["r"]


def stack(first: tuple[dict, dict], second: tuple[dict, dict]) -> tuple[dict, dict]:
    """(config, tensors) of the stacked adapter. Refuses adapters that differ in targets or LoRA variant, or whose
    tensors do not pair up."""
    (c1, t1), (c2, t2) = first, second
    for k in SAME:
        if c1.get(k) != c2.get(k):
            raise ValueError(f"adapters differ in {k}: {c1.get(k)!r} vs {c2.get(k)!r}")
    if c1["use_rslora"] or c1["use_dora"] or c1["modules_to_save"] or c1["bias"] != "none":
        raise ValueError("only plain LoRA (no rsLoRA, DoRA, bias or modules_to_save) stacks by concatenation")
    if t1.keys() != t2.keys():
        raise ValueError(f"adapters hold different tensors: {sorted(t1.keys() ^ t2.keys())[:4]}")
    r = c1["r"] + c2["r"]
    cfg = dict(c1, r=r, lora_alpha=c1["lora_alpha"] + c2["lora_alpha"])
    s = scale(cfg)
    out = {}
    for k in t1:
        if ".lora_A." in k:
            out[k] = torch.cat([t1[k], t2[k]], dim=0)
        elif ".lora_B." in k:
            b1 = t1[k].float() * (scale(c1) / s)
            b2 = t2[k].float() * (scale(c2) / s)
            out[k] = torch.cat([b1, b2], dim=1).to(t1[k].dtype)
        else:
            raise ValueError(f"unexpected adapter tensor {k}")
    return cfg, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", type=Path, required=True, help="the adapter over the base (SFT)")
    ap.add_argument("--second", type=Path, required=True, help="the adapter trained on first merged into the base")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg, tensors = stack(
        *[(json.loads((d / CONFIG).read_text()), load_file(str(d / WEIGHTS))) for d in (a.first, a.second)]
    )
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(a.out / WEIGHTS))
    (a.out / CONFIG).write_text(json.dumps(cfg, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
        if (a.first / name).exists():
            shutil.copy(a.first / name, a.out / name)


if __name__ == "__main__":
    main()
