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


def compile_dynamic(fn):
    """torch.compile with dynamic shapes and Python float constants specialised.

    Unspecialised floats (dynamo's default) turn module constants such as the noise-gate bound into
    0-d CPU graph inputs; in graphs specialised for size-1 batches, Inductor then hands that CPU
    buffer to a CUDA kernel ("CUDA driver error: invalid argument"). Constants should be constants.
    """
    torch._dynamo.config.specialize_float = True
    return torch.compile(fn, dynamic=True)
