"""Project two already issued raw menus through a single physical representative stream."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_bank, observed_issue, observed_issue_rank, observed_issue_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROLES = ("history", "prospective")
TILE = observed_issue.TILE
EXPECTED = {
    "history": (845, 44_268_612, 80_988_167),
    "prospective": (1438, 57_144_709, 166_155_157),
}


def inputs(role):
    """Authenticate the original observations, prices and selected order without grading."""
    require(role in ROLES, "unauthorized diagnostic inventory")
    bank, layout, control, _ = observed_issue_rank.open_all(role, *observed_issue_release.PINS[role])
    require(
        (len(bank.ids), layout.rows, layout.offsets[-1]) == EXPECTED[role]
        and control.shape == (len(observed_issue.CHANNELS), layout.offsets[-1])
        and control.dtype == np.float32
        and not control.flags.writeable
        and not bank.bits.sequential,
        "changed diagnostic inventory",
    )
    return bank, layout, control


@njit(cache=True)
def _merge(a, x, b, y, out):
    """Both packed ordinal and physical structure ID must agree across the two releases."""
    i = j = n = 0
    last_slot = last_row = -1
    while i < len(a) or j < len(b):
        if j == len(b) or (i < len(a) and a[i] <= b[j]):
            slot, row = a[i], x[i]
            i += 1
            if j < len(b) and b[j] == slot:
                if y[j] != row:
                    return -1
                j += 1
        else:
            slot, row = b[j], y[j]
            j += 1
        if slot <= last_slot or row <= last_row:
            return -1
        out[n] = slot
        last_slot = slot
        last_row = row
        n += 1
    return n


def union(first, second):
    """Retain only compressed-bank ordinals. Never join on formula or metric aliases."""
    a, b = first.bits, second.bits
    require(
        a.index.sha256 == b.index.sha256
        and a.index.file == b.index.file
        and a.index.rows == b.index.rows
        and a.sequential == b.sequential
        and a.row.dtype == b.row.dtype == np.dtype("<i4")
        and len(first.sid) == len(a.row)
        and len(second.sid) == len(b.row),
        "different physical banks",
    )
    out = np.empty(len(a.row) + len(b.row), dtype=np.int32)
    n = _merge(a.row, first.sid, b.row, second.sid, out)
    require(n > 0 and out[n - 1] < a.index.rows, "inconsistent physical ordering or alias")
    out.flags.writeable = False
    return observed_bank.Packed(a.index, out[:n], a.sequential)


class Copy(NamedTuple):
    role: str
    tile: int
    src: int
    dst: int
    count: int


def schedule(rows, selected, tile=TILE):
    """Map stream pieces to original projection tiles, splitting at every physical gap.

    A role may have omitted structures inside an otherwise shared formula.
    No absent row gets a price even when its neighbors share the same tile.
    """
    require(tile > 0 and len(rows) > 0, "empty physical stream")
    pieces = [[] for _ in range((len(rows) + tile - 1) // tile)]
    for role, x in selected.items():
        # The merge already checked strict order. Restrict temporary arrays
        # to one block while finding the few physical gaps.
        cuts = [np.array([0], np.int64)]
        for a in range(1, len(x), 1 << 20):
            b = min(len(x), a + (1 << 20))
            cuts.append(a + np.flatnonzero(x[a:b] - x[a - 1 : b - 1] != 1))
        cuts.append(np.array([len(x)], np.int64))
        edges = np.concatenate(cuts)
        starts = np.searchsorted(rows, x[edges[:-1]])
        ends = starts + np.diff(edges) - 1
        require(
            (ends < len(rows)).all()
            and np.array_equal(rows[starts], x[edges[:-1]])
            and np.array_equal(rows[ends], x[edges[1:] - 1]),
            "unmapped physical interval",
        )
        for src, dst, stop in zip(starts.tolist(), edges[:-1].tolist(), edges[1:].tolist(), strict=True):
            while dst < stop:
                block, a = divmod(src, tile)
                local, b = divmod(dst, tile)
                count = min(tile - a, tile - b, stop - dst)
                pieces[block].append(Copy(role, local, a, b, count))
                src += count
                dst += count
    require(all(pieces), "unused physical tile")
    return tuple(tuple(items) for items in pieces)


def verified_plan(layout):
    """Check exact, once-only coverage of the original role and every output channel."""
    plan = layout.tiles(0, layout.rows)
    outputs = []
    for start, stop, span in plan:
        require(
            len(span.owners) > 0
            and (span.owners >= 0).all()
            and (span.owners < len(layout.offsets) - 1).all(),
            "unknown query",
        )
        for i, src, dst, n in span.copies:
            owner = span.owners[i]
            require(
                n > 0
                and 0 <= src < src + n <= stop - start
                and layout.offsets[owner] <= dst < dst + n <= layout.offsets[owner + 1],
                "invalid tile conversion",
            )
            outputs.append((dst, n))
    ordered = np.asarray(sorted(outputs), np.int64)
    require(
        len(ordered) > 0
        and ordered[:, 1].sum() == layout.offsets[-1]
        and np.array_equal(ordered[:, 1].cumsum() - ordered[:, 1], ordered[:, 0]),
        "duplicate or missing output",
    )
    return plan


@dataclass(frozen=True, slots=True, eq=False)
class Stream:
    bits: observed_bank.Packed
    copies: tuple
    plans: dict
    proof: dict

    def tiles(self, lo, hi):
        require(
            0 <= lo < hi <= len(self.bits) and lo % TILE == 0 and (hi % TILE == 0 or hi == len(self.bits)),
            "unaligned physical interval",
        )
        return [(i, min(i + TILE, hi), self.copies[i // TILE]) for i in range(lo, hi, TILE)]


def prepare(sources):
    require(tuple(sources) == ROLES, "invalid role order")
    bits = union(*(sources[r][0] for r in ROLES))
    slots = {r: sources[r][0].bits.row for r in ROLES}
    copies = schedule(bits.row, slots)
    plans = {r: verified_plan(sources[r][1]) for r in ROLES}
    count = sum(map(len, slots.values()))
    proof = dict(
        rows=len(bits),
        packed=data.sha(bits.row),
        file=bits.index.sha256,
        independent=count,
        shared=count - len(bits),
        tiles=len(copies),
        slices=sum(map(len, copies)),
        role_tiles={r: len(plan) for r, plan in plans.items()},
    )
    return Stream(bits, copies, plans, proof)


if __name__ == "__main__":
    start = perf_counter()
    with usage.Scope() as scope:
        result = prepare({r: inputs(r) for r in ROLES})
        print("Physical union", json.dumps(result.proof), "seconds", perf_counter() - start)
    print(usage.process(), scope.report())
