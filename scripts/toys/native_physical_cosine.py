"""Frozen expected-ion rendering and the physical full-spectrum sqrt-intensity cosine.

Numba stores the defining module in its disk cache. Use the same package name in
the model runners, CPU controls and tests, including when launching from a scratch directory.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from numba import njit
from torch.nn import functional as F

if __name__ == "native_physical_cosine":
    raise ImportError("Import scripts.toys.native_physical_cosine from the repository root.")

TOP_PEAKS = 128
SAME_MZ = 1e-6


@triton.jit
def _sum_sorted_runs(Mass, Order, Prob, Output, M: tl.constexpr, BLOCK: tl.constexpr):
    # A lane owns an entire ascending-adjacency run. Sequential FP64 addition
    # preserves stable input order inside mass ties and avoids scatter atomics.
    row = tl.program_id(1)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = row * M
    mz = tl.load(Mass + base + ix, ix < M, other=float("inf")).to(tl.float64)
    prev = tl.load(Mass + base + ix - 1, (ix > 0) & (ix < M), other=-float("inf")).to(tl.float64)
    start = (ix < M) & (mz < float("inf")) & ((mz - prev) > 1e-6)
    idx = tl.load(Order + base + ix, start, other=0)
    total = tl.load(Prob + base + idx, start, other=0.0)
    active = start
    j = ix + 1
    following = tl.load(Mass + base + j, j < M, other=float("inf")).to(tl.float64)
    active = active & ((following - mz) <= 1e-6)
    while tl.sum(active.to(tl.int32), 0) > 0:
        idx = tl.load(Order + base + j, active, other=0)
        total += tl.load(Prob + base + idx, active, other=0.0)
        j += 1
        mz = following
        following = tl.load(Mass + base + j, active & (j < M), other=float("inf")).to(tl.float64)
        active = active & ((following - mz) <= 1e-6)
    tl.store(Output + base + ix, tl.where(start, total, -float("inf")), ix < M)


@njit(cache=True, nogil=True)
def _sum_runs_cpu(mass, order, prob):
    result = np.full(mass.shape, -np.inf, dtype=np.float64)
    for row in range(len(mass)):
        i = 0
        while i < mass.shape[1] and np.isfinite(mass[row, i]):
            start = i
            total = prob[row, order[row, i]]
            i += 1
            while (
                i < mass.shape[1]
                and float(np.float64(mass[row, i]) - np.float64(mass[row, i - 1])) <= SAME_MZ
            ):
                total += prob[row, order[row, i]]
                i += 1
            result[row, start] = total
    return result


def render_top128(log_item, ion_mz, precursor_mz):
    """Render shape [S,M] frozen item laws into sorted [S,128] physical masses/amplitudes.

    All -inf laws and discarded centroids are zero-padded. Full predicted masses
    are sorted *before* reduction, then whole groups compete for the 128 slots.
    The CUDA path uses fixed shapes, supports graph capture, and never reads device
    data back to Python. Float32 model m/z is retained exactly as in Forward.items.
    """
    if log_item.ndim != 2 or log_item.shape != ion_mz.shape or precursor_mz.shape != (len(log_item),):
        raise ValueError("expected equal [S,M] law tensors and [S] native precursor masses")
    s, m = log_item.shape
    if s == 0 or m == 0:
        shape = (s, TOP_PEAKS)
        return ion_mz.new_zeros(shape), log_item.new_zeros(shape, dtype=torch.float32)
    finite = torch.isfinite(log_item)
    prob = torch.where(finite, log_item.double().exp(), 0.0)
    prob = (prob / prob.sum(1, keepdim=True).clamp_min(1e-300)).contiguous()
    mz, order = torch.sort(torch.where(finite, ion_mz, torch.inf), dim=1, stable=True)
    if mz.is_cuda:
        grouped = torch.empty_like(prob)
        _sum_sorted_runs[(triton.cdiv(m, 128), s)](
            mz.contiguous(), order.contiguous(), prob, grouped, m, BLOCK=128, num_warps=4
        )
    else:
        grouped = torch.from_numpy(
            _sum_runs_cpu(mz.contiguous().numpy(), order.contiguous().numpy(), prob.numpy())
        )
    k = min(TOP_PEAKS, m)
    # Stable ordering chooses lower m/z if the cutoff passes through equal grouped weights.
    selected = torch.argsort(grouped, dim=1, descending=True, stable=True)[:, :k]
    selected = selected.sort(dim=1).values
    selected_mz = mz.gather(1, selected)
    gw = grouped.gather(1, selected).clamp_min(0)
    # Reproduce publication's FP32 sqrt-intensity weights → raw intensity → sqrt(p)
    # sequence. Filtering happens after the top-128 allocation and weight normalization.
    w = (gw / gw.sum(1, keepdim=True).clamp_min(1e-300)).float()
    raw = (w / w.amax(1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)).square()
    keep = (raw > 0) & (selected_mz > 0) & (selected_mz.double() <= precursor_mz.double()[:, None] + 0.5)
    raw = torch.where(keep, raw, 0.0).double()
    amp = (raw / raw.sum(1, keepdim=True).clamp_min(1e-300)).sqrt().float()
    # A nonpositive model mass can occur among the smallest sorted masses.
    ordered, ix = torch.sort(torch.where(keep, selected_mz, torch.inf), dim=1, stable=True)
    out_mz = torch.where(torch.isfinite(ordered), ordered, 0.0)
    out_w = amp.gather(1, ix)
    if k < TOP_PEAKS:
        out_mz = F.pad(out_mz, (0, TOP_PEAKS - k))
        out_w = F.pad(out_w, (0, TOP_PEAKS - k))
    return out_mz, out_w


@njit(cache=True, nogil=True)
def normalise_templates(mz, weight, precursor_mz):
    """Convert already selected, ascending centroid weights to the reader's amplitudes.

    Model weights are proportional to sqrt intensity. Input can contain padding.
    Input must already have the renderer's top-128 selection and ascending order.
    """
    out_mz = np.zeros_like(mz)
    amplitude = np.zeros(mz.shape, np.float32)
    for r in range(len(mz)):
        max_w = np.float32(0)
        for j in range(mz.shape[1]):
            max_w = max(max_w, np.float32(weight[r, j]))
        if max_w <= 0:
            continue
        size = 0
        total = 0.0
        for j in range(mz.shape[1]):
            mass = mz[r, j]
            if not (0 < mass <= precursor_mz[r] + 0.5 and weight[r, j] > 0):
                continue
            rel = np.float32(weight[r, j]) / max_w
            raw = rel * rel
            if not raw > 0:
                continue
            out_mz[r, size] = mass
            amplitude[r, size] = raw
            total += raw
            size += 1
        for j in range(size):
            amplitude[r, j] = np.sqrt(amplitude[r, j] / total)
    return out_mz, amplitude


@njit(cache=True, nogil=True)
def score_templates(mz, amplitude, template_index, query_index, q_offsets, q_mz, q_sqrtp):
    """Score exact full-query greedy one-to-one cosine. Missing or empty inputs return NaN.

    All non-padding query peaks must be positive, normalized through precursor+.5 and
    sorted ascending. Template rows are physically filtered and zero-padded to the right.
    Input index -1 is explicit missingness. Other indices address local rows.
    """
    score = np.full(len(query_index), np.nan, np.float32)
    for k in range(len(query_index)):
        t = template_index[k]
        q = query_index[k]
        if t < 0 or q < 0 or t >= len(mz) or q + 1 >= len(q_offsets):
            continue
        i = q_offsets[q]
        end = q_offsets[q + 1]
        if i >= end or mz.shape[1] == 0 or amplitude[t, 0] <= 0:
            continue
        j = 0
        total = 0.0
        while i < end and j < mz.shape[1] and amplitude[t, j] > 0:
            qm = np.float64(q_mz[i])
            rm = np.float64(mz[t, j])
            diff = qm - rm
            if abs(diff) <= max(0.01, 0.00001 * min(qm, rm)):
                total += q_sqrtp[i] * amplitude[t, j]
                i += 1
                j += 1
            elif diff < 0:
                i += 1
            else:
                j += 1
        score[k] = min(1.0, total)
    return score
