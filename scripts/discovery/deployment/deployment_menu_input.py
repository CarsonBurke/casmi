"""Deployment-only, answer-free physical inventories and measured observations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import chem
from casmi.e2s.isomers import formula_keys
from casmi.inverse import observed_search as branch
from scripts.discovery import (
    observed_bank,
    observed_bank_release,
    observed_search,
    panel_spectra,
    refit_spectra,
    refit_spectra_features,
    rel_ions_encode,
)
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_menu_20261212")
ROLE = "deployment-supplement"
DEPTH = 128
POLICY = dict(role=ROLE, allow_evaluation=False, allow_promotion=False, deployment_only=True)


def identify(formula, table, keys, groups):
    """Exact atom counts. A missing formula receives no proposals."""
    require(
        formula.ndim == 2
        and formula.dtype.kind in "iu"
        and formula.shape[1] == len(chem.ELEMENTS)
        and (formula >= 0).all()
        and (formula > 0).any(axis=1).all()
        and len(groups) == len(keys) == len(table)
        and len(table),
        "invalid composition axis",
    )
    k = formula_keys(formula)
    ix = np.searchsorted(keys, k).clip(max=len(keys) - 1)
    selected = groups[ix]
    exact = (k == keys[ix]) & (formula == table[selected]).all(axis=1)
    return np.where(exact, selected, -1).astype("<i4")


def lookup(formula, grid):
    return identify(formula, grid.formula, catalogue._read("formula_key"), catalogue._read("formula_group"))


def routes(groups, grid, banned):
    """Preserve missing owners on the outer axis. Never use −1 as a group index."""
    require(
        groups.ndim == 1
        and groups.dtype.kind == "i"
        and ((groups >= -1) & (groups < len(grid.reps))).all()
        and banned.ndim == 1
        and banned.dtype == np.int64
        and (np.diff(banned) > 0).all(),
        "invalid catalogue or removal axis",
    )
    owner = np.flatnonzero(groups >= 0)
    group = groups[owner]
    start = grid.off[group]
    size = grid.reps[group]
    removed = np.searchsorted(banned, start + size) - np.searchsorted(banned, start)
    visible = size.astype(np.int64) - removed
    require((visible >= 0).all(), "alias underflow")
    return SimpleNamespace(
        owner=owner,
        group=group,
        start=start,
        size=size,
        visible=visible,
        active=visible > 0,
    )


def costs(groups, grid, banned, compressed):
    r = routes(groups, grid, banned)
    distinct, first = np.unique(r.group[r.active], return_index=True)
    width = r.visible[r.active][first]
    # Union of touched physical tiles without enumerating query-candidate incidences.
    # For a historical alias at a tile edge use the whole formula as the I/O upper bound.
    ends = grid.reps.cumsum(dtype=np.int64)[distinct]
    starts = ends - grid.reps[distinct]
    tile = observed_bank.TILE
    needed = np.zeros(len(compressed.off), np.int32)
    np.add.at(needed, starts // tile, 1)
    np.add.at(needed, (ends - 1) // tile + 1, -1)
    touched = np.cumsum(needed[:-1]) > 0
    return dict(
        owners=len(groups),
        served=int(r.active.sum()),
        queries_without_group=int(len(groups) - r.active.sum()),
        groups=len(distinct),
        distinct=int(width.sum()),
        comparisons=int(r.visible.sum()),
        prefixes=int(np.minimum(r.visible, DEPTH).sum()),
        largest=int(width.max(initial=0)),
        alias_slots=int((r.size - r.visible).sum()),
        tile_bound=int(touched.sum()),
        read_bytes_bound=int(np.diff(compressed.off)[touched].sum()),
    )


def footprint(formula):
    """Aggregate costs on an authorized formula table. No projected molecular rows or labels."""
    grid = observed_search.catalogue()
    compressed = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    return costs(lookup(formula, grid), grid, branch.exclusions([]), compressed)


def canonical(batch, names):
    """The sparse encoder uses raw adduct ordinal as a token. Align to the trained axis."""
    require(
        len(set(names)) == len(names) == rel_ions_encode.ADDUCTS
        and len(batch._vocab) == len(set(batch._vocab))
        and set(batch._vocab) <= set(names)
        and batch.adduct_id.dtype.kind in "iu"
        and (batch.adduct_id >= 0).all()
        and (batch.adduct_id < len(batch._vocab)).all(),
        "unknown adduct vocabulary",
    )
    if batch._vocab == names:
        return batch
    index = np.array([names.index(name) for name in batch._vocab], dtype=np.int32)
    return replace(batch, adduct_id=index[batch.adduct_id], _vocab=names)


@dataclass(frozen=True, slots=True, eq=False)
class Measured:
    owners: np.ndarray
    group: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    peaks: np.ndarray
    sha256: str
    width = refit_spectra.WIDTH

    @property
    def ions(self):
        return rel_ions_encode.Ions(self.owners, self.peaks, self.peaks[:, :, 0] > 0, self.sha256)

    def check(self):
        n = len(self.owners)
        require(
            self.owners.dtype == np.uint32
            and self.owners.shape == self.group.shape == (n,)
            and n > 0
            and (self.owners[1:] > self.owners[:-1]).all()
            and self.group.dtype == np.int32
            and (self.group >= -1).all()
            and self.indptr.dtype == np.int64
            and self.indices.dtype == np.int32
            and self.values.dtype == self.peaks.dtype == np.float32
            and self.indptr.shape == (n + 1,)
            and self.indices.shape == self.values.shape == (len(self.indices),)
            and self.peaks.shape == (n, rel_ions_encode.PEAKS, rel_ions_encode.FEATURES)
            and np.isfinite(self.peaks).all()
            and (self.ions.valid.any(1)).all()
            and not (self.ions.valid[:, 1:] & ~self.ions.valid[:, :-1]).any(),
            "invalid deployment observations",
        )
        refit_spectra._validate_csr(self.indptr, self.indices, self.values, n)

    def bank(self):
        grid = observed_search.catalogue()
        banned = branch.exclusions([])
        search = SimpleNamespace(
            ids=self.owners,
            routes=routes(self.group, grid, banned),
            banned=banned,
            sha256=self.sha256,
        )
        return observed_bank.from_search(search, grid, pin=observed_bank_release.SHA, sequential=False)


def encode(batch, formula):
    raw = (panel_spectra.CORPUS / "adducts.txt").read_bytes()
    require(data.sha(np.frombuffer(raw, np.uint8)) == panel_spectra.ADDUCTS_SHA, "changed training tokens")
    batch = canonical(batch, tuple(raw.decode().splitlines()))
    require(len(formula) == len(batch.owners), "missing composition")
    ions = rel_ions_encode.encode(batch)
    # Isotope cursor scans in the original sparse projection require sorted m/z within each scan.
    for i in range(0, len(batch), 8192):
        boundaries = batch.peak_off[i : i + 8193].astype(np.int64)
        mz = batch.mz[boundaries[0] : boundaries[-1]]
        sorted_pairs = mz[1:] >= mz[:-1]
        sorted_pairs[boundaries[1:-1] - boundaries[0] - 1] = True
        require(sorted_pairs.all(), "unsorted acquisition")
    csr = refit_spectra_features.encode(batch)
    grid = observed_search.catalogue()
    group = lookup(formula, grid)
    inputs = Measured(ions.owners, group, *csr, ions.values, "")
    inputs.check()
    summary = costs(
        group, grid, branch.exclusions([]), observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    )
    return inputs, summary
