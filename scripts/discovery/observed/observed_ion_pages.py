"""Measure additional ion observations against already issued physical graphs.

A page contains up to 96 new occurrences. Each active slot stays on exactly
the original virtual owner and candidate column. Only when a scan was wholly
unrepresented can previously identical precursor profiles require splitting
the candidate mask. Extra page rows keep the original number of scans.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scripts.discovery import observed_bridge_channel as modal
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import observed_two_channel as paired
from scripts.discovery.observed_sites import require


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    measured: np.ndarray  # [physical page,96,16] before carrier interpretation
    occurrences: np.ndarray  # [physical page,96] address, -1 padding
    origin: np.ndarray  # [row] parent virtual row
    page: np.ndarray  # [row] physical page id
    ordinal: np.ndarray  # [row] one-based extra page
    index: np.ndarray  # [row,K] parent column, under new profile mask
    channel: np.ndarray  # [row,96] modal search choice


def _profiles(v, batch, x):
    """One carrier profile per virtual row, augmented only for never-exposed scans."""
    first = np.full(len(x.total), -1, np.int32)
    i, j = np.nonzero(x.retained >= 0)
    s = x.scans[i] + v.source.values[i, j, 5].astype(np.int32)
    first[s] = j
    resolved = {}
    absent = np.flatnonzero(first < 0)
    absent_owner = np.searchsorted(x.scans[1:], absent, side="right")
    offset, table, ids = modal.channels()
    for owner in np.unique(absent_owner):
        missing = absent[absent_owner == owner]
        # One representative peak identifies a scan's adduct and precursor.
        # No measured product property enters the posterior.
        queries = np.full(((len(missing) + 95) // 96, 96), -1, np.int32)
        queries.ravel()[: len(missing)] = x.peaks[missing]
        targets = np.full(len(queries), owner, np.int32)
        measurements = tail.decode(batch, x, queries, targets)
        columns, start, count = modal._axis(measurements)
        choices = modal._resolve(
            v.source.index[targets], v.whole, measurements, start, count, offset, table, ids
        )
        row, col = np.divmod(np.arange(len(missing)), 96)
        resolved[owner] = (missing, choices[row, :, columns[row, col]].T)
    for r, q in enumerate(v.owner):
        a, b = x.scans[q : q + 2]
        slots = first[a:b]
        known = v.channel[r, np.maximum(slots, 0)]
        if q not in resolved or not v.index[r].any():
            known[slots < 0] = 0
            yield r, known, v.index[r]
            continue
        missing, choices = resolved[q]
        live = v.index[r] > 0
        original = v.position[r, live] % v.index.shape[1]
        unique, back = np.unique(choices[original], axis=0, return_inverse=True)
        represented = np.zeros_like(v.index[r])
        for j, profile in enumerate(unique):
            mask = np.zeros_like(live)
            mask[live] = back.ravel() == j
            active = np.where(mask, v.index[r], 0)
            require(not np.any((represented > 0) & mask), "repeated carrier split")
            represented += active
            known[missing - a] = profile
            yield r, known.copy(), active
        require(np.array_equal(represented, v.index[r]), "lost newly represented carrier")


def plan(v, batch, x):
    require(
        len(x.retained) == len(v.source.values)
        and np.array_equal(x.peaks, batch.peak_off)
        and np.array_equal(tail.decode(batch, x, x.retained, np.arange(len(x.retained))), v.source.values)
        and np.array_equal(v.restore(v.index), v.source.index),
        "changed observation prefix or menu",
    )
    owner, occurrences = tail.pages(x)
    measured = tail.decode(batch, x, occurrences, owner)
    start = np.searchsorted(owner, np.arange(len(x.retained) + 1))
    rows = []
    for r, profile, index in _profiles(v, batch, x):
        q = v.owner[r]
        if start[q] == start[q + 1]:
            continue
        part = slice(start[q], start[q + 1])
        scan = measured[part, :, 5].astype(np.int32)
        choice = np.where(occurrences[part] >= 0, profile[scan], 0)
        for j, selected in enumerate(choice):
            rows.append((r, start[q] + j, j + 1, index, selected))
    if not rows:
        zeros = np.empty(0, np.int32)
        return Plan(
            measured,
            occurrences,
            zeros,
            zeros,
            zeros,
            np.empty((0, v.index.shape[1]), np.int32),
            np.empty((0, 96), np.uint8),
        )
    origin, page, ordinal, indices, channel = zip(*rows, strict=True)
    result = Plan(
        measured,
        occurrences,
        np.array(origin, np.int32),
        np.array(page, np.int32),
        np.array(ordinal, np.int32),
        np.stack(indices),
        np.stack(channel),
    )
    lengths = np.diff(x.offsets)
    count = (result.occurrences[result.page] >= 0).sum(1)
    expected = lengths[v.owner, None] * (v.index > 0)
    actual = np.zeros_like(expected)
    np.add.at(actual, result.origin, (result.index > 0) * count[:, None])
    require(np.array_equal(expected, actual), "missing or double-counted tail measurements")
    return result


def interpret(measured, channel):
    offsets, table, ids = modal.channels()
    parent = measured[:, :, 6].astype(np.int32)
    local = np.int32(channel & 15)
    require(
        np.all((parent >= 0) & (parent < len(offsets) - 1))
        and np.all(local <= offsets[parent + 1] - offsets[parent]),
        "invalid added precursor branch",
    )
    key = offsets[parent] + np.maximum(local - 1, 0)
    adjusted = measured.copy()
    adjusted[:, :, 6] = ids[key]
    heavy = table[key, 5].astype(np.uint8)
    return adjusted, heavy, table[key, 2], table[key, 4].astype(np.int16)


def events(v, two, extra, rows):
    """Compute only the new measurement assignments on existing physical inventory."""
    index = extra.index[rows]
    measured = extra.measured[extra.page[rows]]
    choice = extra.channel[rows]
    values, heavy, shift, element = interpret(measured, choice)
    single = replace(v.source, index=index, values=measured)
    selected = modal.Conditional(
        single, np.arange(len(index), dtype=np.int32), None, index, values, choice, heavy, None, None, None
    )
    first = modal._events(index, values, selected, heavy, shift, element)
    second = paired._events(selected, two, index)
    return first, second


def load(role, virtual, inventory):
    """Read a signed products increment alongside its original virtual K1 and K2 inputs."""
    from scripts.discovery import observed_ion_pages_issue

    return observed_ion_pages_issue.load(role, virtual, inventory)
