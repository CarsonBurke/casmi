"""Standalone training inputs for path_reader_fit. No assignment or control queries.

The public pin authenticates the final offsets, which bind coordinates, which
bind the full proposal order and detached observations. Row selections are
zero-based ordinals. Physical owner IDs are opaque and never used as offsets.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    cleavage_base,
    ion_bridge,
    ion_two_cut,
    path_reader_fit,
    rel_ions_encode,
    rel_reader_data,
)
from scripts.discovery import deployment_coordinates as physical
from scripts.discovery import deployment_menu as menus
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import deployment_offsets as energy
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def capacity(n, width, distinct, cuts, rings, hits, events):
    """Exact static device payload in Physical, including both stores and training prior."""
    fixed = 24 * n * width + 16  # four CSR vectors, the position gather and the prior
    geometry = 424 * distinct + 8  # site, inventory, exposure and raw offsets
    return fixed + geometry + 6144 * n + 32 * cuts + 33 * rings + 8 * (hits + events)


def _rows(rows, n):
    rows = np.asarray(rows)
    require(
        rows.ndim == 1
        and rows.dtype.kind in "iu"
        and len(rows)
        and (rows[1:] > rows[:-1]).all()
        and rows[0] >= 0
        and rows[-1] < n,
        "expected unique sorted menu ordinals",
    )
    return rows.astype(np.int64, copy=False)


def _subset(off, rows, *values):
    width = off[rows + 1] - off[rows]
    require((width >= 0).all() and width.sum(dtype=np.int64) < 2**31, "invalid subset spans")
    target = np.r_[np.int32(0), np.cumsum(width, dtype=np.int32)]

    slots = np.arange(len(rows))

    def take(x):
        out = np.empty((target[-1], *x.shape[1:]), x.dtype)
        physical.drawings.copy_spans(x, off, rows, out, target, slots)
        return out

    return target, *(take(value) for value in values)


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    menu: menus.Menu
    ions: rel_ions_encode.Ions
    sites: np.ndarray
    bridge: ion_bridge.Inputs
    two: ion_two_cut.Inputs
    offsets: cleavage_base.Energies
    sha256: str

    def __len__(self):
        return len(self.menu.owners)

    @property
    def owners(self):
        return self.menu.owners

    def footprint(self, rows=None):
        a, b = self.bridge, self.two
        n, width = a.index.shape
        if rows is None:
            return capacity(n, width, len(a.sid), len(a.cuts), len(b.ring), len(a.hits), len(b.hits))
        rows = _rows(rows, n)
        selected = np.unique(np.r_[np.int32(0), a.index[rows].ravel()])

        def span(off):
            return int((off[rows * width + width] - off[rows * width]).sum())

        def total(off):
            return int((off[selected + 1] - off[selected]).sum())

        return capacity(
            len(rows), width, len(selected), total(a.cut_off), total(b.ring_off), span(a.hit_off), span(b.off)
        )

    def subset(self, rows):
        """Densely renumber retained drawings, preserving every original ragged slot and orientation."""
        rows = _rows(rows, len(self))
        if len(rows) == len(self):
            return self
        a, b = self.bridge, self.two
        positions = (rows[:, None] * a.index.shape[1] + np.arange(a.index.shape[1])).ravel()
        slots, back = np.unique(np.r_[np.int32(0), a.index[rows].ravel()], return_inverse=True)
        index = back.ravel()[1:].reshape(len(rows), -1).astype(np.int32)
        require(slots[0] == 0 and np.array_equal(slots[index], a.index[rows]), "reindexed physical slots")

        def restrict(pin):
            return hashlib.sha256((pin + data.sha(rows)).encode()).hexdigest()

        menu = menus.Menu(
            self.owners[rows], self.menu.sid[rows], self.menu.scores[rows], restrict(self.menu.sha256)
        )
        ions = rel_ions_encode.Ions(
            menu.owners, self.ions.values[rows], self.ions.valid[rows], restrict(self.ions.sha256)
        )
        bridge = ion_bridge.Inputs(
            index,
            ions.values,
            a.sid[slots],
            a.whole[slots],
            *_subset(a.cut_off, slots, a.cuts, a.mask),
            *_subset(a.hit_off, positions, a.hits),
            role=source.ROLE,
            menu=menu.sha256,
            sha256=restrict(a.sha256),
        )
        ring_off, ring, group = _subset(b.ring_off, slots, b.ring, b.group)
        two = ion_two_cut.Inputs(
            ring_off,
            ring,
            group,
            b.exposure[slots],
            *_subset(b.off, positions, b.hits),
            role=source.ROLE,
            menu=menu.sha256,
            bridge=bridge.sha256,
            sha256=restrict(b.sha256),
        )
        offsets = cleavage_base.Energies(
            menu.sha256,
            restrict(self.offsets.sha256),
            *(
                getattr(self.offsets, key)[rows]
                for key in ("transfer", "joint", "transfer_miss", "joint_miss")
            ),
        )
        require(np.array_equal(bridge.sid[index], menu.sid), "wrong selected physical labels")
        return Inputs(menu, ions, self.sites[slots], bridge, two, offsets, restrict(self.sha256))


def load(pin):
    proof = energy.receipt(pin)
    source = physical.load(proof["binding"]["coordinates"])
    offsets = energy.load(pin, source)
    return Inputs(source.menu, source.ions, source.sites, source.bridge, source.two, offsets, pin)


def training_prior(offsets):
    """An empty set has no ranking target. Keep masked CE and its gradient finite."""
    return torch.where(torch.isneginf(offsets).all(dim=1, keepdim=True), 0.0, offsets)


class Table(path_reader_fit.Physical):
    def __init__(self, pin, *, epochs=path_reader_fit.EPOCHS, rows=None):
        source_data = pin if isinstance(pin, Inputs) else load(pin)
        batch = source_data if rows is None else source_data.subset(rows)
        a, b = batch.bridge, batch.two
        require(
            a.role == b.role == source.ROLE
            and a.sha256 == b.bridge
            and a.menu == b.menu == batch.menu.sha256 == batch.offsets.menu
            and np.array_equal(batch.owners, batch.ions.owners)
            and np.array_equal(a.index != 0, batch.menu.valid)
            and np.array_equal(np.isfinite(batch.offsets.transfer), batch.menu.valid)
            and epochs > 0,
            "unmatched physical menu",
        )
        self.size = len(batch)
        self.owners = batch.owners
        self.offsets = batch.offsets
        self.static_bytes = batch.footprint()
        super().__init__(a, b, batch.sites, epochs=epochs)
        self.prior = training_prior(rel_reader_data.upload(self.offsets.transfer))
        self.proof = dict(
            **source.POLICY,
            menu=a.menu,
            bridges=a.sha256,
            paths=b.sha256,
            release=source_data.sha256,
            offsets=self.offsets.sha256,
            owners=data.sha(self.owners),
            n=self.size,
            width=self.store.width,
            capacity=list(self.cap),
            events=len(b.hits),
            static_bytes=self.static_bytes,
        )

    def __len__(self):
        return self.size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        inputs = load(args.pin)
        print("Path", len(inputs), inputs.sha256, inputs.footprint(), flush=True)
    print(usage.process(), scope.report())
