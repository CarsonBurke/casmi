from __future__ import annotations

import os

import torch


def force_fp16() -> bool:
    return os.environ.get("CASMI_FORCE_FP16", "").strip().lower() in ("1", "true", "yes")


def amp_dtype(device: torch.device | str = "cuda") -> torch.dtype:
    if torch.device(device).type == "cuda" and (
        force_fp16() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        return torch.float16
    return torch.bfloat16


def cuda_autocast(device: torch.device | str, dtype: torch.dtype | None, **kwargs):
    return torch.autocast("cuda", dtype=dtype, enabled=torch.device(device).type == "cuda" and dtype is not None,
                          **kwargs)


def require_fp32_matmul(device: torch.device) -> None:
    if device.type == "cuda" and torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 reference inference requires highest matmul precision")


def inference_autocast_dtype(device: torch.device, *, fp32: bool) -> torch.dtype | None:
    if not fp32:
        return amp_dtype(device)
    require_fp32_matmul(device)
    return None

