"""Inference precision for the device at hand.

Models train in bf16 autocast. The Kaggle scoring rerun runs on T4 / P100 GPUs without native bf16,
where the same models run in fp16 autocast instead (numerically sensitive reductions are already
fp32 islands inside the models).
"""

from __future__ import annotations

import torch


def amp_dtype(device: torch.device | str = "cuda") -> torch.dtype:
    """bf16 where the GPU supports it natively, else fp16."""
    if torch.device(device).type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


def require_fp32_matmul(device: torch.device) -> None:
    """Check IEEE FP32 CUDA matmul before tracing or capturing a reference read."""
    if device.type == "cuda" and torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 reference inference requires highest matmul precision")


def inference_autocast_dtype(device: torch.device, *, fp32: bool) -> torch.dtype | None:
    """Return None to disable autocast in a reference reader."""
    if not fp32:
        return amp_dtype(device)
    require_fp32_matmul(device)
    return None

