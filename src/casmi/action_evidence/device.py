"""Declared native CUDA BF16 execution, with no precision/device fallback."""

import torch


def require_cuda_bf16() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native CUDA BF16 required; no CPU or lower-capability fallback")
