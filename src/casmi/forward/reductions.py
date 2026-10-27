"""Opt-in inference pair reductions. Dense segments remain unqualified on neural GPU batches.

Only CPU-validated descriptors produced with each actual collated buffer may reach
``unsafe=True``. There is no GPU stamp claiming to prove arbitrary GPU tensor contents.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

PAIR_LSE_BACKENDS = ('scatter', 'experimental_segments')
SEGMENT_FIELDS = ('pair_segment_order', 'pair_segment_lengths')
_STRICT_STARTUP_ADMITTED = False


def check_pair_lse_backend(name: str) -> str:
    if name not in PAIR_LSE_BACKENDS:
        raise ValueError(f'unknown pair_lse_backend {name!r}; expected {PAIR_LSE_BACKENDS}')
    return name


def configure_strict_numerics(enabled: bool) -> None:
    """Explicit process startup option; never change CUDA policy after initialization."""
    global _STRICT_STARTUP_ADMITTED
    if not enabled:
        return
    if torch.cuda.is_initialized():
        raise RuntimeError('strict numerics must be configured before CUDA initializes')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    _STRICT_STARTUP_ADMITTED = True


def require_strict_numerics() -> None:
    global _STRICT_STARTUP_ADMITTED
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'):
        raise RuntimeError('experimental segments require explicit strict numerics and CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA')
    if not _STRICT_STARTUP_ADMITTED:
        if torch.cuda.is_initialized():
            raise RuntimeError('strict numerics startup admission must be observed before CUDA initializes')
        _STRICT_STARTUP_ADMITTED = True


def strict_numerics_admitted() -> bool:
    """Whether this process explicitly admitted strict settings before CUDA startup."""
    return _STRICT_STARTUP_ADMITTED


def require_segment_inference(training: bool, device: torch.device) -> None:
    if training or torch.is_grad_enabled():
        raise RuntimeError('experimental segments are inference-only: eval mode and no_grad required')
    if device.type != 'cuda':
        raise RuntimeError('experimental neural segments require CUDA; no CPU model fallback')
    require_strict_numerics()
    require_native_bf16()


def require_native_bf16() -> None:
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('experimental segments require native BF16; no implicit precision fallback')


def _check_segments(pair_row, order, lengths):
    index, order, lengths = map(np.asarray, (pair_row, order, lengths))
    if index.ndim != 1 or index.dtype.kind not in 'iu' or order.dtype != np.int64 or lengths.dtype != np.int64:
        raise ValueError('integer pair_row and int64 segment descriptors required')
    if order.shape != index.shape or lengths.ndim != 1 or not len(lengths):
        raise ValueError('segment descriptor shape mismatch')
    n, size = len(index), len(lengths)
    if np.any(index < 0) or np.any(index >= size) or np.any(order < 0) or np.any(order >= n):
        raise ValueError('pair or permutation index outside range')
    # Each length is bounded by n, so this explicit shape proof makes the vector sum safe.
    if size * n > np.iinfo(np.int64).max or np.any(lengths < 0) or np.any(lengths > n):
        raise ValueError('segment lengths outside safe count range')
    if int(lengths.sum(dtype=np.int64)) != n:
        raise ValueError('segment lengths must sum to all pairs')
    if not np.all(np.bincount(order, minlength=n) == 1):
        raise ValueError('segment order is not a permutation')
    sorted_index = index[order]
    same = sorted_index[1:] == sorted_index[:-1]
    if np.any(sorted_index[1:] < sorted_index[:-1]) or np.any(order[1:][same] < order[:-1][same]):
        raise ValueError('segment order must be stable within sorted groups')
    if not np.array_equal(lengths, np.bincount(index.astype(np.int64, copy=False), minlength=size)):
        raise ValueError('segment lengths do not match actual pair_row')
    return order, lengths


@dataclass(frozen=True, init=False, slots=True)
class ValidatedSegments:
    """Internal CPU descriptor value; construct only by checking the actual pair-row vector."""
    order: np.ndarray
    lengths: np.ndarray

    def __new__(cls):
        raise TypeError('use CPU descriptor build/check validation, not direct construction')

    @classmethod
    def build(cls, pair_row: np.ndarray, size: int) -> ValidatedSegments:
        index = np.asarray(pair_row)
        if index.ndim != 1 or index.dtype.kind not in 'iu' or size < 1:
            raise ValueError('pair_row must be a one-dimensional integer vector with positive output size')
        if np.any(index < 0) or np.any(index >= size):
            raise ValueError('pair_row outside output range')
        order = np.argsort(index, kind='stable').astype(np.int64)
        lengths = np.bincount(index.astype(np.int64), minlength=size).astype(np.int64)
        return cls.check(index, order, lengths)

    @classmethod
    def check(cls, pair_row, order, lengths) -> ValidatedSegments:
        order, lengths = _check_segments(pair_row, order, lengths)
        obj = object.__new__(cls)
        for name, values in (('order', order), ('lengths', lengths)):
            values = values.copy()
            values.flags.writeable = False
            object.__setattr__(obj, name, values)
        return obj


def validate_segment_fields(batch: dict) -> None:
    """Check the actual CPU buffer before transferring it, including finite dummy pairs."""
    if not all(name in batch for name in ('pair_row', *SEGMENT_FIELDS)):
        raise ValueError('missing CPU-validated segment metadata')
    def array(value):
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu':
                raise ValueError('segment validation is a CPU collation contract, not a GPU-to-CPU fallback')
            return value.numpy()
        return value
    _check_segments(*(array(batch[name]) for name in ('pair_row', *SEGMENT_FIELDS)))


def dense_segment_lse(src: torch.Tensor, index: torch.Tensor, order: torch.Tensor,
                      lengths: torch.Tensor) -> torch.Tensor:
    """Full FP32 LSE with dense, fixed-size lengths including empty and dummy groups.

    CUDA callers must have validated these exact descriptors on the actual host buffer.
    CPU is supported only for tiny math fixtures; never used as a neural scoring fallback.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('experimental segments do not support grad-enabled execution')
    if src.dtype != torch.float32 or src.ndim != 2:
        raise ValueError('pair LSE requires two-dimensional FP32 logits')
    if (index.shape != src.shape[:1] or order.shape != index.shape or lengths.ndim != 1
            or not lengths.numel() or index.dtype != torch.int64 or order.dtype != torch.int64
            or lengths.dtype != torch.int64 or any(x.device != src.device for x in (index, order, lengths))):
        raise ValueError('missing or malformed segment descriptors')
    if src.device.type == 'cpu':
        _check_segments(index.numpy(), order.numpy(), lengths.numpy())
    values = src[order]
    maximum = torch.segment_reduce(values, 'max', lengths=lengths, unsafe=True)
    safe = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    total = torch.segment_reduce(torch.exp(values - safe[index[order]]), 'sum', lengths=lengths, unsafe=True)
    return torch.log(total) + safe
