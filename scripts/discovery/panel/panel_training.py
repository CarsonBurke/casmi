"""Drive a prospective producer from complete, verified TRAIN acquisitions.

The trainer gets a one-shot iterator over the pinned role schedule. Returning
a function that writes a native model to a binary stream defers publication
until every step has been consumed. A restart is a new run with explicit
parents. The adjacent recipe is part of the producer's ancestry.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_spectra as spectra


@dataclass(frozen=True)
class Step:
    role: str
    epoch: int  # zero-based within this role
    block: int  # original TrainingSpectra index
    batch: spectra.TrainingBatch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _recipe(*, producer, output, receipt, roles, parents, schedule):
    """Bind role bytes and epoch order before the trainer can see a single block."""
    _require(type(roles) is dict and roles and set(roles) <= ancestry.ROLES, "unknown training roles")
    _require(
        type(schedule) is tuple and all(type(k) is str for k in schedule) and set(schedule) == set(roles),
        "schedule must cover exactly the declared roles",
    )
    _require(
        type(parents) is dict and all(type(p) is ancestry.Parent for p in parents.values()),
        "named parent pins required",
    )
    driver = ancestry._path(producer)
    return dict(
        schema="casmi.board.training.v1",
        driver=dict(file=str(driver), sha256=_sha(driver)),
        code={m.__name__: _sha(Path(m.__file__)) for m in (ancestry, allowed, spectra)},
        wrapper=_sha(Path(__file__)),
        source=dict(plan=allowed.LOCK, pairs=allowed.PAIRS_SHA, measurements=spectra.RECEIPT_SHA),
        parents={name: parent.reference() for name, parent in parents.items()},
        roles={
            role: dict(file=str(ancestry._path(path)), sha256=_sha(Path(path)))
            for role, path in roles.items()
        },
        schedule=list(schedule),
        output=str(ancestry._path(output)),
        receipt=str(ancestry._path(receipt)),
    )


def plan_sha256(**declaration) -> str:
    """Freeze this value before fitting. Planning neither loads spectra nor writes files."""
    return hashlib.sha256(ancestry._encode(_recipe(**declaration))).hexdigest()


def _layout(guard, role_files):
    owners, counts = np.unique(allowed.Allowlist().pairs[:, 1], return_counts=True)
    membership = {}
    for role, source in role_files.items():
        rows = guard.pairs(role)
        _require(hashlib.sha256(rows).hexdigest() == source["sha256"], "changed role bytes")
        ids, n = np.unique(rows[:, 1], return_counts=True)
        ix = np.searchsorted(owners, ids)
        _require(np.array_equal(counts[ix], n), f"incomplete owner in {role}")
        mask = np.zeros(len(owners), dtype=bool)
        mask[ix] = True
        membership[role] = mask
    if "selection" in membership:
        for role, mask in membership.items():
            if role != "selection":
                _require(not np.any(mask & membership["selection"]), "selection owner reused")
    return owners, counts, membership


def _offsets(lengths):
    return np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]


def _subset(batch, keep, counts):
    """Project whole owners, carrying their ragged CE and peak rows together."""
    if keep.all():
        return batch
    scans = np.repeat(keep, counts)
    lengths = np.diff(batch.peak_off)
    peaks = np.repeat(scans, lengths)
    frozen = spectra._immutable
    return spectra.TrainingBatch(
        **{name: frozen(getattr(batch, name)[scans]) for name in spectra.COLUMNS},
        owner_offsets=frozen(_offsets(counts[keep])),
        ce=frozen(batch.ce[scans]),
        peak_off=frozen(_offsets(lengths[scans])),
        mz=frozen(batch.mz[peaks]),
        intensity=frozen(batch.intensity[peaks]),
        _vocab=batch._vocab,
    )


def _steps(data, guard, schedule, layout):
    owners, counts, membership = layout
    width = spectra.OWNERS_PER_BLOCK
    blocks = (len(owners) + width - 1) // width
    _require(len(data) == blocks, "incomplete training source")
    epochs = Counter()
    for role in schedule:
        presented = 0
        for index in range(blocks):
            sl = slice(index * width, (index + 1) * width)
            keep = membership[role][sl]
            if not keep.any():
                continue
            batch = data[index]  # verifies this block's exact physical contents
            repeated = batch.mol_id[1:] == batch.mol_id[:-1]
            _require(
                np.array_equal(batch.owner_offsets, _offsets(counts[sl]))
                and np.array_equal(batch.mol_id, np.repeat(owners[sl], counts[sl]))
                and np.all(~repeated | (batch.scan[1:] > batch.scan[:-1])),
                "unexpected owner or scan orientation",
            )
            selected = _subset(batch, keep, counts[sl])
            guard.require_pairs(role, selected.scan, selected.mol_id)
            presented += len(selected)
            yield Step(role, epochs[role], index, selected)
        _require(presented == len(guard.pairs(role)), "incomplete training epoch")
        epochs[role] += 1


def _write(stack, path, write):
    """Roll back only files this run created, even after a failed serializer."""
    with path.open("xb") as stream:
        stat = os.fstat(stream.fileno())

        def rollback():
            if path.exists() and os.path.samestat(stat, path.lstat()):
                path.unlink()

        stack.callback(rollback)
        write(stream)
    _require(os.path.samestat(stat, path.lstat()), "producer replaced its output")


def fit(
    *,
    producer: Path,
    output: Path,
    receipt: Path,
    roles: dict[str, Path],
    parents: dict[str, ancestry.Parent],
    schedule: tuple[str, ...],
    expected_plan_sha256: str,
    train: Callable[[Iterator[Step]], Callable[[BinaryIO], None]],
) -> ancestry.Parent:
    """Fit one producer. Return the trusted upstream pin only after a complete iteration."""
    declaration = dict(
        producer=producer, output=output, receipt=receipt, roles=roles, parents=parents, schedule=schedule
    )
    spec = _recipe(**declaration)
    driver = ancestry._identity(Path(producer))
    raw = ancestry._encode(spec)
    _require(hashlib.sha256(raw).hexdigest() == expected_plan_sha256, "changed training plan")
    output, receipt = Path(output), Path(receipt)
    recipe = receipt.with_name(receipt.name + ".training.json")
    paths = (output, receipt, recipe)
    _require(len(set(paths)) == 3 and not any(p.exists() for p in paths), "expected fresh product paths")
    with ExitStack() as stack:
        _write(stack, recipe, lambda f: f.write(raw))
        data = spectra.TrainingSpectra()
        # TrainingSpectra compared the header with observed_sources(). Reuse that
        # authenticated namespace instead of rehashing both source tables here.
        header = spectra.RELEASE.read_bytes()
        _require(hashlib.sha256(header).hexdigest() == spectra.RECEIPT_SHA, "changed measurements")
        meta = json.loads(header)
        guard = ancestry.preflight(
            producer=recipe,
            output=output,
            roles=roles,
            parents=parents,
            metadata_sha256=meta["metadata_sha256"],
            structures_sha256=meta["structures_sha256"],
        )
        layout = _layout(guard, spec["roles"])
        completed = False

        def stream():
            nonlocal completed
            yield from _steps(data, guard, schedule, layout)
            completed = True

        steps = stream()
        try:
            write = train(steps)
        finally:
            steps.close()
        _require(completed, "incomplete training iteration")
        _require(callable(write), "expected native model serializer")
        _write(stack, output, write)
        _require(ancestry._identity(Path(producer)) == driver, "changed producer source")
        _require(_recipe(**declaration) == spec, "changed producer inputs")
        _require(_sha(recipe) == expected_plan_sha256, "changed training recipe")
        parent = guard.seal(receipt)
        stack.pop_all()
        return parent
