"""Join authenticated TRAIN packs by physical owner, before any model sees the data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import refit
from scripts.discovery import panel_nested, panel_targets, refit_spectra, refit_structure

PLAN = "a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0"
TEACHER = (0,)
ROOT = Path("data/tmp/discovery_refit_model_20261211")
BATCH = 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def contract():
    packages = (panel_targets, refit_structure, refit_spectra)
    releases = {p.__name__: p.RECEIPT_SHA for p in packages}
    require(all(len(pin) == 64 for pin in releases.values()), "incomplete TRAIN releases")
    return dict(
        plan=PLAN,
        sources={p.__name__: digest(p.__file__) for p in (*packages, panel_nested, refit)},
        adapter=digest(__file__),
        inputs=releases,
    )


def formula_ids(formula):
    require(
        formula.ndim == 2
        and formula.shape[1] == 16
        and formula.dtype.kind in "iu"
        and (formula >= 0).all()
        and formula.any(1).all(),
        "missing composition",
    )
    return np.unique(formula, axis=0, return_inverse=True)[1].reshape(-1)


def check_stream(steps, expected):
    """Authenticate one physical materialization pass for nested.Plan.fit."""
    seen = np.zeros(len(expected), bool)
    for step in steps:
        require(step.role == "fit" and step.epoch == 0, "unexpected training role or pass")
        batch = step.batch
        ix = np.searchsorted(expected[:, 0], batch.scan)
        require(
            len(ix)
            and (ix < len(expected)).all()
            and np.array_equal(expected[ix, 0], batch.scan)
            and np.array_equal(expected[ix, 1], batch.mol_id)
            and len(np.unique(ix)) == len(ix)
            and not seen[ix].any(),
            "unexpected or repeated fit pair",
        )
        seen[ix] = True
    require(seen.all(), "missing fit observations")


@dataclass(frozen=True)
class Inputs:
    spectra: refit_spectra.Spectra
    bits: np.ndarray
    groups: np.ndarray
    binding: dict


def _join(rows, labels, ix, structure, source):
    owners = labels.owners[ix]
    x = source.for_fit(rows)
    require(
        np.array_equal(x.owners, owners)
        and np.array_equal(structure.owners, owners)
        and x.width == refit.WIDTH
        and structure.bits.shape == (len(owners), refit.BITS // 8)
        and structure.bits.dtype == np.uint8
        and len(np.unique(labels.keys[ix])) == len(owners),
        "incomplete or misaligned owner inputs",
    )
    groups = formula_ids(structure.formula)
    binding = dict(
        **contract(),
        pairs=sha(rows),
        owners=sha(owners),
        keys=sha(labels.keys[ix]),
        n=len(owners),
        scans=len(rows),
        nnz=len(x.indices),
        formulas=int(groups.max()) + 1,
    )
    return Inputs(x, structure.bits, groups, binding)


def fitting(plan, teacher):
    """Only signed complete complements are eligible for moments and negatives."""
    require(plan.sha256 == PLAN, "unexpected plan")
    rows = plan.fit_rows(teacher)
    labels = panel_targets.load()
    ix = labels.teacher(plan, teacher)
    structure = refit_structure.load().for_fit(rows, teacher=teacher)
    require(not np.isin(labels.fold[ix], teacher).any(), "receiver in fitting role")
    return _join(rows, labels, ix, structure, refit_spectra.load())


def receiver(plan):
    """Open fold 0 only for the separately frozen scoring command."""
    require(plan.sha256 == PLAN, "unexpected plan")
    rows = plan.rows(0)
    labels = panel_targets.load()
    ix = labels.indices(np.unique(rows[:, 1]))
    require(
        np.array_equal(ix, np.flatnonzero(labels.fold == 0))
        and not np.isin(labels.family[ix], labels.family[labels.fold != 0]).any(),
        "wrong receiver assignment",
    )
    data = refit_structure.load()
    require(np.array_equal(data.owners, labels.owners), "misaligned receiver structures")

    @dataclass(frozen=True)
    class Candidates:
        owners: np.ndarray
        bits: np.ndarray
        formula: np.ndarray

    structure = Candidates(data.owners[ix], data.bits[ix], data.formula[ix])
    inputs = _join(rows, labels, ix, structure, refit_spectra.load())
    return inputs, labels.keys[ix], labels.family[ix]


def grouped_batches(groups, epochs, *, size=BATCH, chunk=32):
    """Keep isomers together and mix compositions. Each real query appears once."""
    n = len(groups)
    if n == 0 or size < 1 or chunk < 1:
        raise ValueError("empty batch schedule")
    batches = (n + size - 1) // size
    schedule = np.empty((epochs, batches * size), dtype=np.int64)
    rng = np.random.default_rng(37883)
    _, codes, counts = np.unique(groups, return_inverse=True, return_counts=True)
    base = counts.cumsum() - counts
    subgroup = (counts + chunk - 1) // chunk
    offsets = subgroup.cumsum() - subgroup
    position = np.arange(n)
    for epoch in schedule:
        # Draw a fresh ordering within each composition then shuffle whole
        # chunks. A large composition cannot monopolize a full batch.
        perm = rng.permutation(n)
        order = perm[np.argsort(codes[perm], kind="stable")]
        g = codes[order]
        block = offsets[g] + (position - base[g]) // chunk
        priority = rng.permutation(subgroup.sum())[block]
        epoch[:n] = order[np.argsort(priority, kind="stable")]
        epoch[n:] = epoch[(batches - 1) * size]
    return schedule.reshape(epochs, batches, size), np.arange(batches * size).reshape(-1, size) < n


class Device:
    """Only local role rows, no key, family, owner, acquisition or fold IDs."""

    def __init__(self, data, device="cuda"):
        x = data.spectra
        limit = int(np.diff(x.indptr).max())
        n = len(x.owners)
        self.indices = torch.empty((n, limit), dtype=torch.int32, device=device)
        dtype = torch.bfloat16 if self.indices.is_cuda else torch.float32
        self.weights = torch.empty_like(self.indices, dtype=dtype)
        offsets = torch.tensor(x.indptr, device=device)
        cols = torch.tensor(x.indices, device=device)
        val = torch.tensor(x.values, device=device)
        local = torch.arange(limit, device=device)
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            pos = offsets[a:b, None] + local
            pad = pos >= offsets[a + 1 : b + 1, None]
            pos.masked_fill_(pad, 0)
            self.indices[a:b] = cols[pos].masked_fill_(pad, x.width)
            self.weights[a:b] = val[pos].masked_fill_(pad, 0)
        self.packed = torch.tensor(data.bits, device=device)
        self.shifts = torch.arange(7, -1, -1, device=device).byte()
        self.groups = torch.tensor(data.groups, device=device)

    def observations(self, ids):
        return self.indices[ids].long(), self.weights[ids]

    def fingerprints(self, ids):
        return refit.unpack(self.packed[ids], self.shifts).float()

    def prior(self):
        # Jeffreys smoothing keeps even the rarest compounds finite.
        total = torch.zeros(self.packed.shape[1] * 8, device=self.packed.device)
        for part in self.packed.split(2048):
            total += refit.unpack(part, self.shifts).sum(0, dtype=torch.float32)
        return torch.logit((total + 0.5) / (len(self.packed) + 1))
