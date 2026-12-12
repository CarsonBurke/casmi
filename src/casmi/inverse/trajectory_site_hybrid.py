"""Decode exact compact observation and boundary dictionaries inside the ragged gather.

The two physical kernels share a slot gather and return the ordinary signed
Batch tensors. Prefixes, capacity tests, padding, side marks and every
subsequent physical operator use the original ABI.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from casmi.inverse import cleavage_pack as k1
from casmi.inverse import cleavage_two_pack as k2


@triton.jit
def _edge(CODES, INVENTORY, SITES, ERROR, draw, src, live, dst, CUT, ROOT):
    code = tl.load(CODES + src, live, 0)
    index = (code >> 40).to(tl.int32)
    for j in tl.static_range(3):
        word = tl.load(INVENTORY + index * 3 + j, live, 0)
        if j == 0:
            word |= code & 0xFFFFFFFFFF
        tl.store(CUT + dst * 3 + j, word, live)
    low = code.to(tl.int32)
    u = low & 255
    v = (low >> 8) & 255
    a = tl.load(SITES + draw * 48 + u, live & (u < 48), 0).to(tl.uint32)
    b = tl.load(SITES + draw * 48 + v, live & (v < 48), 0).to(tl.uint32)
    if tl.max((live & (((a & 255) == 0) | ((b & 255) == 0))).to(tl.int32), 0):
        tl.atomic_or(ERROR, 1, sem="relaxed")
    tl.store(ROOT + dst, a.to(tl.uint64) | (b.to(tl.uint64) << 32), live)


@triton.jit
def _physical(
    PLAN,
    SIZES,
    INDEX,
    C_OFF,
    OFF,
    RAW,
    H_OFF,
    CODES,
    INVENTORY,
    SITES,
    MOL,
    HITS,
    GROUP,
    THEORY,
    PTR,
    TAGS,
    WHOLE,
    EXPOSURE,
    CUT,
    ROOT,
    CAND,
    CLASS,
    HIT,
    OWNER,
    LINK,
    ERROR,
    C,
    K: tl.constexpr,
    RING: tl.constexpr,
):
    row = tl.program_id(0)
    if RING:
        plan = PLAN + (row // K) * 4
        valid = tl.load(SIZES + 2) == 0
    else:
        plan = PLAN + (row // K) * 3
        valid = tl.load(SIZES) != 0
    slot = tl.load(plan) + row % K
    draw = tl.load(INDEX + slot, valid, 0)
    if RING:
        for d in tl.static_range(3):
            tl.store(WHOLE + row * 3 + d, tl.load(MOL + draw * 3 + d, valid, 0))
        tl.store(EXPOSURE + row, tl.load(THEORY + draw, valid, 0))
    if valid:
        first = tl.load(OFF + slot)
        n = tl.load(OFF + slot + 1) - first
        src = tl.load(RAW + draw)
        if RING:
            begin = first + tl.load(plan + 2)
            delta = tl.load(plan + 3)
            c0 = tl.load(C_OFF + slot)
            cn = tl.load(C_OFF + slot + 1) - c0
            cbase = c0 + tl.load(plan + 1)
            start = tl.load(PTR + slot // K)
            stop = tl.load(PTR + slot // K + 1)
        else:
            begin = first + tl.load(plan + 1)
            delta = tl.load(plan + 2)
        lane = tl.arange(0, 32)
        for offset_edge in tl.range(0, n, 32):
            t = offset_edge + lane
            live = t < n
            out = begin + t
            _edge(CODES, INVENTORY, SITES, ERROR, draw, src + t, live, out, CUT, ROOT)
            tl.store(CAND + out, row, live)
            if RING:
                tl.store(CLASS + out, tl.load(GROUP + src + t, live, 0), live)
            else:
                for d in tl.static_range(3):
                    tl.store(WHOLE + out * 3 + d, tl.load(MOL + draw * 3 + d), live)
        lo = tl.load(H_OFF + slot)
        hi = tl.load(H_OFF + slot + 1)
        for base in tl.range(lo, hi, 32):
            pos = base + lane
            live = pos < hi
            dst = pos + delta
            code = tl.load(HITS + pos, live, 0)
            if RING:
                address = start + (code & 65535)
                value = tl.load(TAGS + address, live & (address < stop), 0) | (
                    (code >> 16 & 65535).to(tl.int64) << 16
                )
                low = value.to(tl.int32)
                channel = (low >> 8) & 255
                mode = channel >> 5
                i = (low >> 16) & 255
                j = (low >> 24) & 255
                ring = mode >= 2
                size = tl.where(ring, n, cn)
                pair = live & ring & (i < n) & (j < n)
                gi = tl.load(GROUP + src + i, pair, 0)
                gj = tl.load(GROUP + src + j, pair, 0)
                bad = live & (
                    (address >= stop)
                    | ((low & 255) >= 96)
                    | ((channel & 15) > 12)
                    | (mode > 3)
                    | (i >= size)
                    | (j >= size)
                    | (i == j)
                    | (ring & ((i <= j) | (gi != gj)))
                )
                offset = tl.where(ring, C + begin, cbase)
                left = 2 * (offset + i) + (mode & 1)
                right = 2 * (offset + j) + (mode != 3).to(tl.int32)
                tl.store(OWNER + dst, row, live)
                tl.store(LINK + 2 * dst, tl.where(bad, 0, left), live)
                tl.store(LINK + 2 * dst + 1, tl.where(bad, 0, right), live)
                tl.store(HIT + dst, value, live)
            else:
                local = (code.to(tl.int32) >> 8) & 255
                bad = live & (local >= n)
                tl.store(HIT + dst, code, live)
                tl.store(LINK + dst, tl.where(bad, 0, begin + local), live)
            if tl.max(bad.to(tl.int32), 0):
                tl.atomic_or(ERROR, 1, sem="relaxed")


def _assemble(store, ids, c, r, e, second):
    if not (
        ids.ndim == 1
        and len(ids) > 0
        and ids.is_contiguous()
        and ids.dtype == torch.int32
        and ids.device == store.device
        and ids.is_cuda
        and min(c, r, e) >= 0
        and max(3 * (c + r), 2 * e, len(ids) * store.width * 3) < 2**31
    ):
        raise ValueError("invalid mixed physical batch")
    b, k = len(ids), store.width
    active = b * k
    n = r if second else c
    device = ids.device

    def buf(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)

    one = store.k1 if second else store
    with torch.cuda.device(device):
        plan = buf(b, 4 if second else 3)
        sizes = buf(3 if second else 2)
        error = buf()
        if second:
            k2._prefix[(1,)](
                ids,
                one.c_off,
                store.r_off,
                store.h_off,
                plan,
                sizes,
                error,
                len(one.index),
                c,
                r,
                e,
                b,
                k,
                triton.next_power_of_2(b),
            )
        else:
            k1._prefix[(1,)](
                ids,
                one.c_off,
                one.h_off,
                plan,
                sizes,
                error,
                len(one.index),
                c,
                e,
                b,
                k,
                triton.next_power_of_2(b),
            )
        whole = buf(active if second else c, 3, dtype=torch.int64)
        edge = buf(n, 3, dtype=torch.int64)
        roots = buf(n, dtype=torch.int64)
        candidate = buf(n)
        edge_live = buf(n, dtype=torch.bool)
        hit = buf(e, dtype=torch.int64)
        link = buf(e, 2) if second else buf(e)
        hit_live = buf(e, dtype=torch.bool)
        group = buf(n, dtype=torch.uint8) if second else None
        exposure = buf(active, dtype=torch.int64) if second else None
        source = buf(e) if second else None
        if second:
            column = (store.r_off, store.raw, store.h_off, store.ring)
            config = (store.group, store.exposure, store.ptr, store.tags)
        else:
            column = (one.c_off, one.raw_off, one.h_off, one.cuts)
            config = (None,) * 4
        _physical[(active,)](
            plan,
            sizes,
            one.index,
            one.c_off,
            *column,
            one.inventory,
            one.sites,
            one.whole,
            store.hits,
            *config,
            whole,
            exposure,
            edge,
            roots,
            candidate,
            group,
            hit,
            source,
            link,
            error,
            c,
            k,
            second,
            num_warps=1,
        )
        if n or e:
            grid = (triton.cdiv(max(n, e), 256),)
            if second:
                k2._pad[grid](
                    sizes,
                    edge,
                    roots,
                    candidate,
                    group,
                    edge_live,
                    hit,
                    source,
                    link.view(torch.int64),
                    hit_live,
                    r,
                    e,
                    256,
                )
            else:
                k1._padding[grid](
                    sizes, edge, whole, roots, candidate, edge_live, hit, link, hit_live, c, e, 256
                )
        root = roots.view(torch.uint8).reshape(n, 2, 4)
        edges = edge.view(torch.uint8).reshape(n, 24)
        measured = hit.view(torch.uint8).reshape(e, 8)
        if second:
            return k2.Batch(
                whole.view(torch.uint8),
                exposure.view(torch.int32).reshape(active, 2),
                edges,
                root,
                candidate,
                group,
                edge_live,
                measured,
                source,
                link,
                hit_live,
                error.bool(),
            )
        return k1.Batch(
            edges, whole.view(torch.uint8), root, candidate, edge_live, measured, link, hit_live, error.bool()
        )


class Primary:
    def batch(self, ids, c, h):
        return _assemble(self, ids, c, 0, h, False)


class Secondary:
    def batch(self, ids, c, r, e):
        return _assemble(self, ids, c, r, e, True)
