"""Rank only the four signed proposals. No source, molecular store or query feature input."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import polars as pl

LIMIT = 25
ROLES = ("parent", "site", "pure", "mixed")
MIXTURES = {
    "union": (1, 1, 2, 2),
    "no_pure": (1, 1, 0, 2),
    "no_mixed": (1, 1, 2, 0),
    "no_measured": (0, 0, 2, 2),
    "no_site": (2, 0, 2, 2),
}
OUTPUTS = (*ROLES, *MIXTURES, "interleave")
DENOMINATOR = math.lcm(*range(1, LIMIT + 1))


def pad(row):
    if len(row) > LIMIT:
        raise ValueError("source list over budget")
    return [value if value else None for value in row] + [None] * (LIMIT - len(row))


def votes(row):
    result = {}
    for rank, value in enumerate(row, 1):
        if value:
            result.setdefault(value, DENOMINATOR // rank)
    return result


def combined(ballots, weights, ties):
    """Consensus at drawing-spelling level. Sorting uses exact rational sums."""
    totals = {}
    for ballot, weight in zip(ballots, weights, strict=True):
        if weight:
            for smi, value in ballot.items():
                totals[smi] = totals.get(smi, 0) + weight * value
    return sorted(totals, key=lambda smi: (-totals[smi], ties[smi], smi))


def interleave(streams):
    """Spend exactly one slot on the scheduled stream even when it has no more candidates."""
    streams = list(map(iter, streams))
    used = set()
    out = []
    for slot in range(LIMIT):
        item = next((v for v in streams[slot % len(streams)] if v and v not in used), None)
        if item is not None:
            used.add(item)
        out.append(item)
    return out


def merge(rows):
    if len(rows) != len(ROLES):
        raise ValueError("incorrect component count")
    rows = [pad(row) for row in rows]
    result = dict(zip(ROLES, rows, strict=True))
    ballots = [votes(row) for row in rows]
    ties = {v: hashlib.blake2b(v.encode(), digest_size=8).digest() for v in set().union(*ballots)}
    for name, weights in MIXTURES.items():
        result[name] = pad(combined(ballots, weights, ties)[:LIMIT])
    measured = combined(ballots, (1, 1, 0, 0), ties)
    result["interleave"] = interleave([measured, rows[2], rows[3]])
    return result


def issue(folder):
    if {p.name for p in folder.iterdir()} != {"offers.arrow"} or (folder / "offers.arrow").is_symlink():
        raise ValueError("unexpected input")
    frame = pl.read_ipc(folder / "offers.arrow")
    if tuple(frame.columns) != ("molecule_id", *ROLES) or not frame["molecule_id"].is_unique().all():
        raise ValueError("proposal schema")
    rows = [merge(offers) for offers in frame.select(*ROLES).iter_rows()]
    response = pl.DataFrame(rows, schema={k: pl.List(pl.String) for k in OUTPUTS})
    frame.select("molecule_id").hstack(response).write_ipc(folder / "ranked.arrow")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    issue(parser.parse_args().folder)
