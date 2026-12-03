"""Export a fitted linear part as a standard PEFT LoRA adapter, so evaluation loads it like any SFT adapter.

The weight delta is factorised by SVD, B = U sqrt(S), A = sqrt(S) V^T, with lora_alpha = r (scale 1). At the default
rank (the delta's full rank) the adapter reproduces the fitted weight exactly up to float error; a lower rank is
lossy and the relative residual is returned.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def lora_factors(delta: torch.Tensor, rank: int | None = None) -> tuple[torch.Tensor, torch.Tensor, float]:
    """(A [r, in], B [out, r], relative Frobenius residual) with delta ~= B @ A."""
    U, S, Vh = torch.linalg.svd(delta.double(), full_matrices=False)
    r = min(delta.shape) if rank is None else min(rank, min(delta.shape))
    s = S[:r].sqrt()
    B, A = U[:, :r] * s, s[:, None] * Vh[:r]
    resid = float((delta.double() - B @ A).norm() / delta.double().norm().clamp(min=1e-30))
    return A.float(), B.float(), resid


def save_adapter(
    out_dir: Path,
    module_name: str,
    native_weight: torch.Tensor,
    fitted_weight: torch.Tensor,
    base_model: str,
    rank: int | None = None,
) -> dict:
    A, B, resid = lora_factors(fitted_weight.detach().float().cpu() - native_weight.detach().float().cpu(), rank)
    r = A.shape[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            f"base_model.model.{module_name}.lora_A.weight": A.contiguous(),
            f"base_model.model.{module_name}.lora_B.weight": B.contiguous(),
        },
        str(out_dir / "adapter_model.safetensors"),
    )
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": r,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": [module_name],
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return {"rank": r, "relative_residual": resid}
