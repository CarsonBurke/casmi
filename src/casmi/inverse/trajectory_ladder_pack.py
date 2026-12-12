"""Expand the shared physical index into exact, candidate-local event batches.

Storage contains integer references to 7-word bridge signatures and
owner-specific chemical assignments. Preserve the candidate-local peak,
cut and incidence axes in both directions. No dense offer × peak × cut
intermediate. Dynamic menus require only a new per-block order and cost.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from casmi.inverse.cleavage_pack import Batch


class Physical(NamedTuple):
    batch: Batch
    owner: Tensor
    output: Tensor
    moments: Tensor


def reference(data, ids, active, block):
    """Unpadded CPU materialization used for independent GPU parity tests."""
    rows = np.asarray(ids, dtype=np.int64)[:, None] * block + np.arange(block)
    valid = np.asarray(active, bool)[:, None] & (rows < len(data["hit_count"]))
    slot = np.where(valid, rows, 0).ravel()
    owner, draw, size, out, base = data["entry"].astype(np.int64).T
    end = size.cumsum()
    entry = np.searchsorted(end, slot, side="right")
    local = slot - (end - size)[entry]
    output = np.where(valid.ravel(), out[entry] + local, len(data["hit_count"]))
    draw = draw[entry] + local
    start = data["cut_off"][draw]
    count = (data["cut_off"][draw + 1] - start) * valid.ravel()
    row = np.repeat(np.arange(len(slot), dtype=np.int32), count)
    index = np.arange(len(row)) - (count.cumsum() - count)[row]
    sig = data["code"][start[row] + index]
    key = data["mass"][sig] + base[entry[row]]
    code = data["signature"][sig]
    first = data["hit_off"][key]
    number = data["hit_off"][key + 1] - first
    edge = np.repeat(np.arange(len(row), dtype=np.int32), number)
    rank = np.arange(len(edge)) - (number.cumsum() - number)[edge]
    hit = data["hits"][first[edge] + rank].copy()
    hit[:, 1] = index[edge]
    if not np.array_equal(
        np.bincount(row[edge], minlength=len(slot)), data["hit_count"][slot] * valid.ravel()
    ):
        raise ValueError("inconsistent physical count")
    as_tensor = torch.as_tensor
    batch = Batch(
        as_tensor(code[:, :24]),
        as_tensor(code[:, 24:48]),
        as_tensor(code[:, 48:].reshape(-1, 2, 4)),
        as_tensor(row),
        torch.ones(len(row), dtype=torch.bool),
        as_tensor(hit),
        as_tensor(edge),
        torch.ones(len(edge), dtype=torch.bool),
        torch.tensor(False),
    )
    return Physical(
        batch, as_tensor(owner[entry].astype(np.int32)), as_tensor(output), as_tensor(data["moments"][key])
    )


@triton.jit
def _tag(START, N, TAG, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    lo = tl.load(START + i)
    hi = tl.load(START + i + 1, i + 1 < N, lo)
    for j in tl.range(lo, hi, BLOCK):
        lane = j + tl.arange(0, BLOCK)
        tl.store(TAG + lane, i, lane < hi)


@triton.jit
def _pack(
    RAW,
    BASE,
    C_END,
    H_END,
    CODE,
    SIG,
    MASS,
    OFFSET,
    HITS,
    CUT,
    MOL,
    ROOTS,
    CAND,
    KEY,
    HIT,
    EDGE,
    ERROR,
    C: tl.constexpr,
    H: tl.constexpr,
):
    # One warp per complete candidate. Prefix offsets for hits are
    # computed on the smaller cut axis. No ordering-dependent atomics.
    q = tl.program_id(0)
    cp = tl.load(C_END + q - 1, q > 0, 0)
    hp = tl.load(H_END + q - 1, q > 0, 0)
    ce = tl.load(C_END + q)
    he = tl.load(H_END + q)
    start = tl.load(RAW + q)
    base = tl.load(BASE + q)
    lane = tl.arange(0, 32)
    for a in tl.range(0, ce - cp, 32):
        local = a + lane
        j = cp + local
        live = (j < ce) & (j < C)
        sig = tl.load(CODE + start + local, live, 0)
        key = base + tl.load(MASS + sig, live, 0)
        for k in tl.static_range(3):
            tl.store(CUT + j * 3 + k, tl.load(SIG + sig * 7 + k, live, 0), live)
            tl.store(MOL + j * 3 + k, tl.load(SIG + sig * 7 + 3 + k, live, 0), live)
        tl.store(ROOTS + j, tl.load(SIG + sig * 7 + 6, live, 0), live)
        tl.store(CAND + j, q, live)
        tl.store(KEY + j, key, live)
        begin = tl.load(OFFSET + key, live, 0)
        n = tl.load(OFFSET + key + 1, live, 0) - begin
        target = hp + tl.cumsum(n, 0) - n
        for rank in tl.range(0, tl.max(n, 0)):
            dst = target + rank
            keep = (rank < n) & (dst < he) & (dst < H)
            value = tl.load(HITS + begin + rank, keep, 0)
            value = value | (local.to(tl.int64) << 8)
            tl.store(HIT + dst, value, keep)
            tl.store(EDGE + dst, j, keep)
        hp += tl.sum(n, 0)
    if (hp != he) | (ce > C) | (he > H):
        tl.atomic_or(ERROR, 1, sem="relaxed")


class Store:
    """Read-only compressed archive. Padded slots write only to the terminal sentinel."""

    def __init__(self, data, block):
        def upload(a):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                return torch.from_numpy(np.asarray(a)).cuda()

        if not len(data["entry"]) or len(data["hit_count"]) >= 2**31:
            raise ValueError("invalid projection length")
        if len(data["entry"]) >= 2**31 or block < 1:
            raise ValueError("invalid block dimensions")
        self.block = block
        self.lane = torch.arange(block, dtype=torch.int32, device="cuda")
        self.entry = upload(data["entry"])
        self.count = upload(data["hit_count"].view(np.int16))
        self.n = len(self.count)
        steps = torch.zeros(len(self.entry) + 1, device="cuda", dtype=torch.int32)
        torch.cumsum(self.entry[:, 2], dim=0, out=steps[1:])
        self.start = steps
        self.tag = torch.empty(self.n, device="cuda", dtype=torch.int32)
        if int(steps[-1]) != self.n:
            raise ValueError("wrong total number of physical candidates")
        _tag[(len(self.entry),)](steps, len(steps), self.tag, 512)
        self.c_off = upload(data["cut_off"])
        self.code = upload(data["code"])
        self.sig = upload(data["signature"]).view(torch.int64)
        self.mass = upload(data["mass"])
        self.offset = upload(data["hit_off"])
        self.hits = upload(data["hits"]).view(torch.int64)
        self.moments = upload(data["moments"])

    def batch(self, ids: Tensor, active: Tensor, cap) -> Physical:
        c, h = cap
        slot = (ids[:, None] * self.block + self.lane).flatten()
        live = (active[:, None] & (slot.view(-1, self.block) < self.n)).flatten()
        slot = torch.where(live, slot, 0)
        e = self.tag[slot]
        owner, first, _, out, base = self.entry[e].unbind(1)
        local = slot - self.start[e]
        draw = first + local
        output = torch.where(live, out + local, self.n)
        raw = self.c_off[draw]
        c_end = ((self.c_off[draw + 1] - raw) * live).cumsum(0, dtype=torch.int32)
        h_end = ((self.count[slot].int() & 65535) * live).cumsum(0, dtype=torch.int32)
        # base and owner are strided fields of the entry record.
        base = base.contiguous()
        sizes = torch.stack([c_end[-1], h_end[-1]])
        cut = torch.empty((c, 24), dtype=torch.uint8, device=ids.device)
        parent = torch.empty_like(cut)
        roots = cut.new_empty((c, 2, 4))
        candidate = ids.new_zeros(c)
        key = ids.new_zeros(c)
        hit = cut.new_zeros((h, 8))
        edge = ids.new_zeros(h)
        bad = ids.new_zeros(())
        _pack[(len(slot),)](
            raw,
            base,
            c_end,
            h_end,
            self.code,
            self.sig,
            self.mass,
            self.offset,
            self.hits,
            cut.view(torch.int64),
            parent.view(torch.int64),
            roots.flatten(1).view(torch.int64),
            candidate,
            key,
            hit.view(torch.int64),
            edge,
            bad,
            c,
            h,
            num_warps=1,
        )
        c_live = torch.arange(c, device=ids.device, dtype=torch.int32) < sizes[0]
        h_live = torch.arange(h, device=ids.device, dtype=torch.int32) < sizes[1]
        batch = Batch(cut, parent, roots, candidate, c_live, hit, edge, h_live, bad.bool())
        return Physical(batch, owner.contiguous(), output.long(), self.moments[key])


def check(data, ids, active, block, got):
    """Validate every reconstructed byte in a real packed device batch."""
    target = reference(data, ids, active, block)
    if got.batch.overflow.item():
        raise ValueError("overflow while verifying real path")
    for name in ("cut", "whole", "roots", "candidate", "hit", "edge"):
        dst = getattr(target.batch, name)
        src = getattr(got.batch, name)[: len(dst)].cpu()
        if not torch.equal(dst, src):
            raise ValueError(f"different physical {name} field")
    n = len(target.batch.cut)
    if (
        int(got.batch.cut_live.sum()) != n
        or int(got.batch.hit_live.sum()) != len(target.batch.hit)
        or not torch.equal(target.moments, got.moments[:n].cpu())
        or not torch.equal(target.owner, got.owner.cpu())
        or not torch.equal(target.output, got.output.cpu())
    ):
        raise ValueError("wrong assignment, support or address")
