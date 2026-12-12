"""Detached independent-observation role for coverage studies. No whole-library inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import fit_projection, refit_model_data, refit_spectra
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_external_prior_20261212/supplement")
COPY = "b8075d1e65ceb66ee84b2a4d67e18b20be583c6dfb07fb472f860bf02d73efe8"
CONTROL = "463681c738dbefc79277aa488f96fb406e5149b2a3eaf36f535092847c327535"
N = 247
SCANS = 508
FAMILIES = 215


@dataclass(frozen=True, slots=True, eq=False)
class Supplement:
    spectra: refit_spectra.Spectra
    bits: np.ndarray
    ions: np.ndarray
    formula: np.ndarray
    groups: np.ndarray
    family: np.ndarray
    sha256: str

    @property
    def owners(self):
        return self.spectra.owners

    def __len__(self):
        return len(self.owners)


def schema():
    return dict(
        schema="casmi.discovery.independent-acquisitions.v1",
        role="supplement_only",
        allow_promotion=False,
        allow_evaluation=False,
        owners=N,
        scans=SCANS,
        families=FAMILIES,
        copy=COPY,
        control=CONTROL,
        reader=digest(__file__),
        producer=digest(Path(__file__).with_name("external_prior_issue.py")),
    )


def layouts(n, m, nnz):
    return dict(
        owners=("<u4", (n,)),
        owner_offsets=("<i8", (n + 1,)),
        scan=("<u4", (m,)),
        indptr=("<i8", (n + 1,)),
        indices=("<i4", (nnz,)),
        values=("<f4", (nnz,)),
        bits=("u1", (n, 1152)),
        ions=("<f4", (n, 96, 16)),
        formula=("<i2", (n, 16)),
        groups=("<i8", (n,)),
        family=("<i4", (n,)),
    )


def validate(x):
    require(
        np.array_equal(x.groups, refit_model_data.formula_ids(x.formula))
        and (x.family >= 0).all()
        and (x.owners[1:] > x.owners[:-1]).all()
        and ((x.owners >= 274194) & (x.owners < 413901)).all()
        and x.bits.any(1).all()
        and np.isfinite(x.ions).all()
        and (x.ions[:, :, 0] > 0).any(1).all(),
        "invalid independent structures or ion tuples",
    )
    s = x.spectra
    require(
        s.owner_offsets[0] == 0
        and s.owner_offsets[-1] == len(s.scan)
        and np.all(np.diff(s.owner_offsets) > 0)
        and len(np.unique(s.scan)) == len(s.scan)
        and ((s.scan >= 2184776) & (s.scan < 2579713)).all(),
        "invalid independent scan roster",
    )
    ordered = s.scan[1:] > s.scan[:-1]
    ordered[s.owner_offsets[1:-1] - 1] = True
    require(ordered.all(), "incorrect scan order")
    refit_spectra._validate_csr(s.indptr, s.indices, s.values, len(x))
    return x


def _open(root, pin):
    doc = json.loads(fit_projection._read(root / "receipt.json", pin))
    nnz = doc["nnz"]
    require(
        doc["scope"] == schema() and type(nnz) is int and N <= nnz <= N * refit_spectra.MAX_TOKENS,
        "wrong supplementary scope",
    )
    files = doc["files"]
    layout = layouts(N, SCANS, nnz)
    require(
        files.keys() == layout.keys() and {x.name for x in root.iterdir()} == {*layout, "receipt.json"},
        "untrusted independent payload",
    )

    def raw(k):
        dtype, shape = layout[k]
        return fit_projection._read(root / k, files[k], int(np.prod(shape)) * np.dtype(dtype).itemsize)

    def array(k):
        dtype, shape = layout[k]
        return np.frombuffer(raw(k), dtype).reshape(shape)

    spectra = refit_spectra.Spectra(*(raw(k) for k in refit_spectra.TYPES), pin)
    view = Supplement(spectra, *(array(k) for k in ("bits", "ions", "formula", "groups", "family")), pin)
    require(len(np.unique(view.family)) == FAMILIES, "incomplete family roster")
    return validate(view)
