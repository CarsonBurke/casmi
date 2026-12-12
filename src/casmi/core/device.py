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


def cuda_autocast(device: torch.device | str, dtype: torch.dtype | None, **kwargs):
    """CUDA autocast at `dtype` for work on `device`, and a disabled context elsewhere or where `dtype` is None (an
    fp32 reference read, `inference_autocast_dtype`). Enabled `torch.autocast("cuda", dtype=torch.bfloat16)` asks the
    current CUDA device whether it supports bf16, which initialises CUDA, so a CPU scorer on a host with a visible GPU
    would take a CUDA context it never uses; on a CPU tensor it computes nothing differently either way. `kwargs`:
    `torch.autocast`'s others (`cache_enabled`)."""
    return torch.autocast("cuda", dtype=dtype, enabled=torch.device(device).type == "cuda" and dtype is not None,
                          **kwargs)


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

