"""One-pass evidence prefix over a signed Structure runtime and its physical stream.

Every visible row is scored. Only the work to reprice a bounded prefix uses full
precision. The margin check is conditional on the caller's native error bound.
"""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from scripts.discovery.observed_fast import BITS, TILE, WIDTH, Projector, lookup, precision, require


class Offers:
    """Keep bytes for reranking and the largest discarded evidence per owner."""

    def __init__(self, n, keep, device):
        self.scores = torch.full((n, keep), -torch.inf, dtype=torch.float64, device=device)
        self.positions = torch.full((n, keep), -1, dtype=torch.int64, device=device)
        self.bits = torch.zeros((n, keep, WIDTH), dtype=torch.uint8, device=device)
        self.discarded = self.scores[:, 0].clone()

    def admit(self, ids, first, packed, evidence):
        k = self.scores.size(1)
        joined = torch.cat((self.scores.index_select(0, ids), evidence), dim=1)
        prices, order = torch.topk(joined, k + 1, dim=1)
        self.discarded[ids] = torch.maximum(self.discarded.index_select(0, ids), prices[:, -1])
        order = order[:, :k]
        old = order.clamp_max(k - 1)
        new = (order - k).clamp_min(0)
        # Gather old values before replacing anything, including reordered ties.
        previous = self.positions.index_select(0, ids).gather(1, old)
        pos = torch.where(order < k, previous, new + first)
        carried = self.bits.index_select(0, ids).gather(1, old[..., None].expand(-1, -1, WIDTH))
        self.bits[ids] = torch.where((order < k)[..., None], carried, packed[new])
        self.positions[ids] = torch.where(prices[:, :k].isfinite(), pos, -1)
        self.scores[ids] = prices[:, :k]


def offsets(bank, layout):
    sel = layout.routes
    r = bank.search.routes
    prob, size = r.probability[sel], r.visible[sel]
    require(np.all(prob > 0) and np.isfinite(prob).all(), "invalid route weights")
    for i, j in zip(layout.route_off[:-1], layout.route_off[1:], strict=True):
        require(i == j or abs(prob[i:j].sum() - 1) < 1e-9, "invalid owner evidence")
    return np.log(prob) - np.log(size)


def sweep(model, q, reader, layout, correction, keep, *, capture):
    """Route only span copies. A tile rectangle contains extra, ineligible rivals."""
    plan = layout.tiles(0, layout.rows)
    ids = torch.as_tensor(np.concatenate([s.owners for _, _, s in plan]), device=q.device)
    count = int(layout.offsets[-1])
    extra = torch.repeat_interleave(
        torch.as_tensor(correction, device=q.device),
        torch.as_tensor(np.diff(layout.slot), device=q.device),
        output_size=count,
    )
    approx = q.new_full((count,), torch.nan) if capture else None
    offers = Offers(len(q), keep, q.device)
    projector = Projector(model, q, lookup(q))
    finiteness = torch.ones((), dtype=torch.bool, device=q.device)
    used = cursor = copied = 0
    events = []
    for i, (a, b, span, packed) in enumerate(reader.read(0, layout.rows)):
        require(a == cursor and b - a == len(packed) and span is plan[i][2], "out-of-order stream")
        cursor = b
        take = ids[used : used + len(span.owners)]
        used += len(take)
        if i % 64 == 1:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        raw = projector(packed, take)
        finiteness &= raw.isfinite().all()
        evidence = extra.new_full(raw.shape, -torch.inf)
        for row, src, dest, width in span.copies:
            where = slice(dest, dest + width)
            piece = raw[row, src : src + width]
            if capture:
                approx[where] = piece
            evidence[row, src : src + width] = piece + extra[where]
            copied += width
        offers.admit(take, a, packed, evidence)
        if i % 64 == 1:
            end.record()
            events.append((start, end))
    require(cursor == layout.rows and used == len(ids) and copied == count, "incomplete score coverage")
    require(finiteness.item(), "nonfinite candidate prices")
    samples = [a.elapsed_time(b) for a, b in events]
    audit = dict(
        tiles=len(plan),
        copies=copied,
        read_wait_s=reader.read_seconds,
        sampled_device_ms=np.percentile(samples, (5, 50, 95, 100)).tolist() if samples else [],
    )
    return offers, approx, audit


def physical_to_logical(layout, position):
    """Recover the signed score slot and route for each live physical row."""
    logical = np.full_like(position, -1)
    route = np.full_like(position, -1)
    for i, row in enumerate(position):
        live = row >= 0
        a, b = layout.route_off[i : i + 2]
        physical = row[live]
        g = a + np.searchsorted(layout.ends[a:b], physical, side="right")
        require(np.all(g < b) and np.all(physical >= layout.starts[g]), "owner missing physical row")
        logical[i, live] = layout.slot[g] + physical - layout.starts[g]
        route[i, live] = g
    return logical, route


def reprice(rt, model, q, plan, bits, position):
    """Reuse one code matrix for many query blocks of the original GEMM shape.

    Keeping both original dimensions matters for rounding in cuBLAS, in
    particular on the partial last tile. Target only the live prefix pairs.
    """
    x, y = np.nonzero(position >= 0)
    physical = position[x, y]
    sizes = np.array([(b - a, len(span.owners)) for a, b, span in plan], np.int64)
    kind, group = np.unique(sizes[physical // TILE], axis=0, return_inverse=True)
    out = q.new_zeros((len(q) * position.shape[1], 3))
    raw = bits.flatten(0, 1)
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    total = calls = 0
    for j, (rows, owners) in enumerate(kind.tolist()):
        subset = np.flatnonzero(group == j)
        for start in range(0, len(subset), rows):
            batch = subset[start : start + rows]
            idx = x[batch] * position.shape[1] + y[batch]
            # Preserve the model's original row count, including tail blocks.
            use = torch.as_tensor(np.resize(idx, rows), device=q.device)
            code = model.candidate(rt.unpack(raw.index_select(0, use), shifts).float())
            owner, begin, inverse = np.unique(x[batch], return_index=True, return_inverse=True)
            ordinal = torch.as_tensor(np.resize(owner, -(-len(owner) // owners) * owners), device=q.device)
            rank = torch.as_tensor(inverse % owners, device=q.device)
            col = torch.arange(len(idx), device=q.device)
            for p in range(0, len(owner), owners):
                qi = q.index_select(0, ordinal[p : p + owners])
                sl = slice(begin[p], begin[p + owners] if p + owners < len(owner) else len(idx))
                z = torch.stack(
                    (qi @ code.T, qi[:, :BITS] @ code[:, :BITS].T, qi[:, BITS:] @ code[:, BITS:].T), dim=1
                )
                out[use[sl]] = z[rank[sl], :, col[sl]]
                calls += 1
            total += rows
    result = out.view(*position.shape, 3).cpu().numpy()
    require(np.isfinite(result).all(), "nonfinite exact reprice")
    return result, dict(rescored=len(x), padded_rows=total, dot_blocks=calls)


def rank(rt, bank, layout, cert, depth, position, exact, discarded, correction):
    """Restore stable order, skip duplicate keys, then check the *refilled* boundary."""
    n = len(position)
    slot, route = physical_to_logical(layout, position)
    score = exact[:, :, 0] + correction[route]
    result = {
        name: np.full((n, depth), -1 if np.issubdtype(dtype, np.integer) else 0, dtype)
        for name, dtype in rt.FIELDS.items()
    }
    banned = [set() for _ in range(n)]
    gap = np.full(n, np.inf)
    pending = set(range(n))
    while pending:
        for i in pending:
            valid = np.flatnonzero(slot[i] >= 0)
            stable = valid[np.argsort(slot[i, valid])]
            p = rt.prefix(score[i, stable], depth, banned[i])
            take = stable[p]
            for field, value in (
                ("positions", slot[i, take]),
                ("sid", bank.sid[position[i, take]]),
                ("groups", bank.search.routes.group[layout.routes[route[i, take]]]),
                ("scores", score[i, take]),
                *((key, exact[i, take, c]) for c, key in enumerate(rt.CHANNELS)),
            ):
                result[field][i, : len(p)] = value
                result[field][i, len(p) :] = -1 if field in ("positions", "sid", "groups") else 0
            if np.isfinite(discarded[i]):
                gap[i] = score[i, take[-1]] - discarded[i] if len(take) == depth else -np.inf
        repeated, _ = rt.repeats(result["sid"], cert, cert.resolve)
        pending = set()
        for i, k in repeated:
            row = np.sort(slot[i, slot[i] >= 0])
            x = np.searchsorted(row, result["positions"][i, k])
            require(x not in banned[i] and x < len(row), "duplicate removal stalled")
            banned[i].add(x)
            pending.add(i)
    return SimpleNamespace(**result), slot, gap


@torch.inference_mode()
def serve(rt, bank, model, stream_type, cert, *, bound, depth=128, keep=256, capture=None):
    """Evidence only. Fall back to the signed path if any query lacks separation."""
    require(keep > depth > 0 and np.isfinite(bound) and bound >= 0, "invalid rescue policy")
    start = perf_counter()
    layout = rt.Layout(bank)
    if not layout.rows:
        out, audit = rt.serve(bank, model, stream_type, cert, cert.resolve, depth=depth)
        return SimpleNamespace(**{k: v[rt.POLICIES.index("evidence")] for k, v in out.items()}), audit
    q = rt.encode(model, bank.search.sparse, layout)
    correction = offsets(bank, layout)
    reader = stream_type(bank, layout)
    torch.cuda.synchronize()
    encoded = perf_counter()
    with precision():
        offers, approx, audit = sweep(model, q, reader, layout, correction, keep, capture=capture is not None)
    position = offers.positions.cpu().numpy()
    discarded = offers.discarded.cpu().numpy()
    finished = perf_counter()
    require(np.array_equal((position >= 0).sum(1), np.minimum(keep, np.diff(layout.offsets))), "short rescue")
    require(np.array_equal(np.isfinite(discarded), np.diff(layout.offsets) > keep), "bad discarded count")
    exact, extra = reprice(rt, model, q, layout.tiles(0, layout.rows), offers.bits, position)
    repriced = perf_counter()
    m, slot, gap = rank(rt, bank, layout, cert, depth, position, exact, discarded, correction)
    if capture is not None:
        capture.update(
            approx=approx.cpu().numpy(),
            slot=slot,
            correction=correction,
            exact=exact,
            discarded=discarded,
            layout=layout,
            gap=gap,
        )
    uncertain = gap <= bound
    if uncertain.any():
        out, _ = rt.serve(bank, model, stream_type, cert, cert.resolve, depth=depth)
        m = SimpleNamespace(**{k: v[rt.POLICIES.index("evidence")] for k, v in out.items()})
    finite = gap[np.isfinite(gap)]
    audit.update(
        **extra,
        estimate=float(bound),
        uncertain=int(uncertain.sum()),
        min_gap=float(finite.min()) if len(finite) else None,
        encode_s=encoded - start,
        sweep_s=finished - encoded,
        reprice_s=repriced - finished,
        order_s=perf_counter() - repriced,
    )
    return m, audit
