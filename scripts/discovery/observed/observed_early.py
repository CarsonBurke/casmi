"""Apply a linear conditional posterior to physical catalogue tiles before pruning."""

from __future__ import annotations

import numpy as np
import torch
from numba import njit

from casmi.inverse import conditional_residual as model
from casmi.inverse import relational, residual_kernel
from scripts.discovery import observed_transfer as core

VOCAB = residual_kernel.VOCAB
RADII = relational.RADII


@torch.inference_mode()
def scalar_table(models, ions):
    """Fold four radius-specific coefficient rows into each owner's rooted code table."""
    bank, active, params = models
    w = params["joint"]["coeff"]
    if w.shape != (45,) or tuple(RADII) != ((1, 1023), (1024, 3072), (4096, 6144), (10240, 6144)):
        raise ValueError("changed conditional logit layout")
    if ions.shape[1:] != (96, 16) or ions.dtype != np.float32 or not np.isfinite(ions).all():
        raise ValueError("expected raw ion cells")
    device = active.device
    coefficients = w.new_zeros((VOCAB, 8))
    for radius, (start, count) in enumerate(RADII):
        coefficients[start : start + count] = w[1:33].view(4, 8)[radius]
    observed = torch.as_tensor(ions, device=device)
    cells = model.ion_cells(observed, observed[..., 0] > 0)[:, active]
    out = w.new_empty((len(ions), VOCAB))
    for i in range(0, len(ions), 256):
        table = core._table(bank, cells[i : i + 256])
        out[i : i + 256] = (table * coefficients).sum(-1)
    return out.cpu().numpy()


@njit(cache=True, inline="always")
def _mix(value):
    # Arithmetic is in Z/(2**32). The final remainder is that of *signed* int32.
    v = np.uint32(value)
    v = np.uint32((v ^ (v >> 16)) * 0x45D9F3B)
    v = np.uint32((v ^ (v >> 16)) * 0x45D9F3B)
    return np.int32(v ^ (v >> 16))


@njit(cache=True, nogil=True)
def _encode(sites, codes, count):
    """Identical color refinement to relational.rooted on 48-site packed graphs."""
    current = np.empty(49, np.int32)
    next_color = np.empty_like(current)
    seen = np.full(VOCAB, -1, np.int32)
    for row in range(len(sites)):
        n = 0
        for j in range(48):
            atom = sites[row, j]
            if atom[0] == 0:
                break
            n += 1
            current[n] = _mix(atom[0] | (atom[1] << 8) | (atom[2] << 16) | (atom[3] << 24))
        used = 0
        for radius in range(4):
            offset, width = RADII[radius]
            for i in range(n):
                value = current[i + 1]
                if radius:
                    total = 0
                    for k in range(4, 8):
                        tag = sites[row, i, k]
                        if not tag:
                            break
                        dst = tag & 63
                        if not 1 <= dst <= n:
                            raise ValueError("invalid neighbor")
                        bond = ((tag >> 6) + 1) * 0x1E35A7BD
                        total += _mix(current[dst] ^ bond)
                    value = _mix((value * 0x45D9F3B) ^ total)
                    next_color[i + 1] = value
                code = np.int64(value) % width + offset
                if seen[code] != row:
                    seen[code] = row
                    codes[row, used] = code
                    used += 1
            if radius:
                current, next_color = next_color, current
        if n == 0:
            raise ValueError("empty drawing")
        count[row] = used


def codes(sites):
    if sites.dtype != np.uint8 or sites.shape[1:] != (48, 8) or not sites.flags.c_contiguous:
        raise ValueError("expected physical sites [S,48,8]")
    out = np.empty((len(sites), 192), np.int16)
    count = np.empty(len(sites), np.uint8)
    _encode(sites, out, count)
    return out, count


@njit(cache=True, nogil=True)
def accumulate(out, codes, counts, table, numeric, begin, end, base, owner):
    """Each range has a single owner, unique destination and ordered graph rows."""
    for p in range(len(begin)):
        values = table[owner[p]]
        dest = base[p]
        for j in range(begin[p], end[p]):
            row = numeric[j]
            total = 0.0
            for k in range(counts[row]):
                total += values[codes[row, k]]
            out[dest + j - begin[p]] = total


@njit(cache=True, nogil=True)
def _public(rows, terms, result):
    for i in range(len(rows)):
        c = rows[i]
        result[i] = (
            terms[0, c[0]]
            + terms[1, c[1]]
            + terms[2, c[2]]
            + terms[3, c[3]]
            + terms[4, c[4]]
            + terms[5, c[5]]
            + terms[6, c[6]]
        )


def public_table(coeff):
    if coeff.shape != (12,) or not np.isfinite(coeff).all():
        raise ValueError("wrong public coefficients")
    out = np.zeros((7, 256))
    grid = np.arange(256)
    out[:6] = coeff[:6, None] * (grid.astype(np.float32) * np.float32(15 / 255)).astype(float)
    out[6] = ((grid[:, None] >> np.arange(6)) & 1) @ coeff[6:].astype(float)
    return out


def public_prices(packed, terms):
    if (
        packed.dtype != np.uint8
        or packed.shape[1:] != (7,)
        or terms.shape != (7, 256)
        or (packed[:, 6] >= 64).any()
    ):
        raise ValueError("invalid encoded public fields")
    out = np.empty(len(packed), np.float32)
    _public(packed, terms, out)
    return out
