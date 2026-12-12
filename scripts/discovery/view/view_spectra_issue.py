"""Bind complementary adduct and energy balanced views to the signed fit role."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import fit_projection as fit
from scripts.discovery import panel_spectra as physical
from scripts.discovery import refit_spectra as sparse
from scripts.discovery import refit_spectra_features as encoder
from scripts.discovery import view_spectra as pack
from scripts.discovery.refit_model_data import require


def select(batch, indices, counts):
    """Gather whole measurement slices including every peak, CE value and adduct."""
    lengths = np.diff(batch.peak_off)[indices]
    require((lengths > 0).all() and (counts > 0).all() and counts.sum() == len(indices), "empty acquisition")
    off = sparse._offsets(lengths)
    positions = np.repeat(batch.peak_off[indices] - off[:-1], lengths) + np.arange(off[-1])
    return physical.TrainingBatch(
        **{key: getattr(batch, key)[indices] for key in physical.COLUMNS},
        ce=batch.ce[indices],
        owner_offsets=sparse._offsets(counts),
        peak_off=off,
        mz=batch.mz[positions],
        intensity=batch.intensity[positions],
        _vocab=batch._vocab,
    )


def split(owner, adduct, ce, scan):
    """Split close energy pairs within adducts. Opposite orientation every other pair."""
    power = np.where(ce > 0, ce, 0)
    width = np.count_nonzero(power, axis=1)
    mean = power.sum(1) / np.maximum(width, 1)
    order = np.lexsort((scan, width, mean, adduct, owner))
    i = np.arange(len(order))
    new = np.r_[True, owner[order[1:]] != owner[order[:-1]]]
    boundary = new.copy()
    boundary[1:] |= adduct[order[1:]] != adduct[order[:-1]]
    rank = i - np.maximum.accumulate(new * i)
    local = i - np.maximum.accumulate(boundary * i)
    # The last unpaired scan of an adduct keeps the parity of the owner-wide
    # rank. Otherwise odd adduct counts could accumulate in one view.
    paired = (local % 2 == 1) | ~np.r_[boundary[1:], True]
    flip = paired & (local % 4 >= 2)
    side = np.empty(len(order), bool)
    side[order] = (rank % 2 == 1) ^ flip ^ (owner[order] % 2 == 1)
    return side


def scatter(batch, selected):
    """Encode the singleton owners once. Replicate those sparse rows at write time."""
    owners, counts = np.unique(batch.mol_id[selected], return_counts=True)
    side = split(batch.mol_id[selected], batch.adduct_id[selected], batch.ce[selected], batch.scan[selected])
    single = counts == 1
    side[np.repeat(single, counts)] = False
    n = len(owners)
    first, second = selected[~side], selected[side]
    left = np.add.reduceat((~side).astype(np.int64), sparse._offsets(counts)[:-1])
    right = counts - left
    require((left > 0).all() and (np.abs(left - right) <= 1).all(), "invalid partition")
    grouped = select(batch, np.r_[first, second], np.r_[left, right[~single]])
    ptr, cols, val = encoder.encode(grouped)
    # Both public axes stay in canonical ascending scan order within an owner.
    yield owners, left, batch.scan[first], ptr[: n + 1], cols[: ptr[n]], val[: ptr[n]]
    lookup = np.where(single, np.arange(n), n + np.cumsum(~single) - 1)
    lengths = np.diff(ptr)[lookup]
    off = sparse._offsets(lengths)
    positions = np.repeat(ptr[lookup] - off[:-1], lengths) + np.arange(off[-1])
    scans = batch.scan[selected[side | np.repeat(single, counts)]]
    yield owners, np.maximum(right, 1), scans, off, cols[positions], val[positions]


class Writer:
    def __init__(self, stage, view, stack):
        self.view = view
        self.files = {k: stack.enter_context((stage / f"{view}_{k}").open("xb")) for k in sparse.TYPES}
        self.hashes = {k: hashlib.sha256() for k in self.files}
        self.scans = self.tokens = 0
        self.put("owner_offsets", [0])
        self.put("indptr", [0])

    def put(self, key, values):
        raw = np.ascontiguousarray(values, dtype=sparse.TYPES[key]).view(np.uint8)
        self.files[key].write(raw)
        self.hashes[key].update(raw)

    def append(self, owners, counts, scan, ptr, cols, val):
        self.put("owners", owners)
        self.put("owner_offsets", self.scans + np.cumsum(counts))
        self.put("scan", scan)
        self.put("indptr", self.tokens + ptr[1:])
        self.put("indices", cols)
        self.put("values", val)
        self.scans += len(scan)
        self.tokens += len(cols)

    def filespec(self):
        return {
            f"{self.view}_{k}": dict(bytes=f.tell(), sha256=self.hashes[k].hexdigest())
            for k, f in self.files.items()
        }


def build(stage, stream, rows):
    header = pack._header()
    by_owner = rows[np.lexsort((rows[:, 0], rows[:, 1]))]
    owners = np.unique(by_owner[:, 1])
    started = process_time()
    ix = 0
    with ExitStack() as stack:
        writers = [Writer(stage, v, stack) for v in pack.VIEWS]
        for i, batch in enumerate(stream):
            take = np.isin(batch.owners, owners, kind="sort", assume_unique=True)
            selected = np.flatnonzero(np.repeat(take, np.diff(batch.owner_offsets)))
            if not len(selected):
                continue
            end = ix + len(selected)
            require(
                np.array_equal(by_owner[ix:end, 0], batch.scan[selected])
                and np.array_equal(by_owner[ix:end, 1], batch.mol_id[selected]),
                "substituted fit pair",
            )
            ix = end
            for writer, parts in zip(writers, scatter(batch, selected), strict=True):
                writer.append(*parts)
            if i == 7:
                print("Profile", ix, process_time() - started, usage.process(), flush=True)
        require(ix == len(rows) and header == pack._header(), "changed fit projection")
        files = writers[0].filespec() | writers[1].filespec()
    raw = (json.dumps(dict(header, files=files), sort_keys=True, indent=2) + "\n").encode()
    (stage / "receipt.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def issue():
    target = pack.ROOT
    require(not target.exists() and not target.is_symlink(), "occupied release")
    rows = fit.fit_rows()
    with TemporaryDirectory(prefix=".views_", dir=target.parent) as temp:
        stage = Path(temp).relative_to(Path.cwd())
        pin = build(stage, physical.TrainingSpectra(), rows)
        require(not pack.FIT or pin == pack.FIT, "non-reproducible views")
        for p in stage.iterdir():
            p.chmod(0o444)
        views = pack._open(stage, pin, rows)
        stats = [
            dict(
                owners=len(x),
                scans=len(x.scan),
                tokens=len(x.indices),
                counts=np.quantile(np.diff(x.indptr), [0, 0.5, 0.95, 1]).tolist(),
            )
            for x in views
        ]
        size = sum(p.stat().st_size for p in stage.iterdir())
        stage.rename(target)
    return dict(pin=pin, views=stats, size=size)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(result, usage.process(), scope.report())
