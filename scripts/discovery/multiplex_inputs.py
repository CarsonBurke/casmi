"""Immutable external transfer-only measurements, independent of main model roles."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from scripts.discovery import fit_projection, refit_model_data, refit_spectra
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_multiplex_transfer_20261212/observations")
APPROVAL = "8babf90a8c8de91129b81495ef1293fe8e6dbd3c61d42b8b6f6e0714c987a176"
EVENTS = 2931
OWNERS = 4113
ASSIGNMENTS = 6369
COMPONENTS = 1909
FOLDS = 5


def scope():
    return dict(
        schema="casmi.weak-measurements.v1",
        role="isolated_multiplex_diagnostic",
        allow_protected_comparison=False,
        allow_inference=False,
        allow_promotion=False,
        eligibility=APPROVAL,
        reader=digest(__file__),
        producer=digest(Path(__file__).with_name("multiplex_issue.py")),
    )


def balanced(units, k=FOLDS):
    ids, ix, size = np.unique(units, return_inverse=True, return_counts=True)
    require(len(ids) >= k and k >= 2, "too few independence units")
    load = np.zeros(k, np.int64)
    group = np.empty(len(ids), np.int64)
    for i in np.argsort(-size, kind="stable"):
        j = int(np.argmin(load))
        group[i] = j
        load[j] += size[i]
    return group[ix]


def _functional(keys, labels):
    order = np.argsort(keys)
    return ((np.diff(keys[order]) != 0) | (np.diff(labels[order]) == 0)).all()


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    ions: np.ndarray
    bits: np.ndarray
    formula: np.ndarray
    labels: np.ndarray
    label_offsets: np.ndarray
    components: np.ndarray
    units: np.ndarray
    fold: np.ndarray

    @property
    def width(self):
        return np.diff(self.label_offsets)

    @property
    def event(self):
        return np.repeat(np.arange(len(self.ions)), self.width)

    @property
    def first(self):
        return self.labels[self.label_offsets[:-1]]

    def validate(self):
        n, o = len(self.ions), len(self.bits)
        require(
            self.labels.ndim == 1
            and self.label_offsets.shape == (n + 1,)
            and self.label_offsets[0] == 0
            and self.label_offsets[-1] == len(self.labels)
            and self.labels.dtype == self.label_offsets.dtype == np.int64
            and (self.width > 0).all()
            and np.array_equal(np.unique(self.labels), np.arange(o)),
            "incomplete assignments",
        )
        require(
            self.ions.shape == (n, 96, 16)
            and self.ions.dtype == np.float32
            and np.isfinite(self.ions).all()
            and (self.ions[:, 0, 0] > 0).all()
            and (self.ions[:, :, 5] == 0).all()
            and (self.ions[:, :, 9] <= 1).all()
            and self.bits.shape == (o, 1152)
            and self.bits.dtype == np.uint8
            and self.bits.any(1).all()
            and self.formula.shape == (o, 16)
            and self.formula.dtype == np.int16,
            "invalid acquisition or labels",
        )
        require(np.unique(self.event * o + self.labels).size == len(self.labels), "repeated positive")
        formula = refit_model_data.formula_ids(self.formula)
        require(
            all(x.shape == (n,) and x.dtype == np.int64 for x in (self.components, self.units, self.fold))
            and _functional(self.event, formula[self.labels])
            and _functional(self.labels, self.components[self.event])
            and _functional(self.components, self.units)
            and _functional(formula[self.first], self.units)
            and np.array_equal(self.fold, balanced(self.units)),
            "roles, chemistry, or acquisition overlap",
        )
        refit_spectra._validate_csr(self.indptr, self.indices, self.values, n)
        return self

    def sets(self, fold):
        require(isinstance(fold, int) and 0 <= fold < FOLDS, "invalid transfer fold")
        learn = self.fold != fold
        held = ~learn
        require(
            not np.isin(self.labels[learn[self.event]], self.labels[held[self.event]]).any(),
            "shared teacher and receiver label",
        )
        return np.flatnonzero(learn), np.flatnonzero(held)


def _open(root, pin):
    proof = json.loads(fit_projection._read(root / "receipt.json", pin))
    require(proof["scope"] == scope(), "not a diagnostic-only source")
    raw = fit_projection._read(root / "acquisitions.npz", proof["data"], proof["size"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as file:
        require(set(file.files) == {f.name for f in fields(Inputs)}, "unknown diagnostic fields")
        data = {}
        for k in file.files:
            a = file[k]
            data[k] = np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)
    x = Inputs(**data).validate()
    require(
        len(x.ions) == EVENTS
        and len(x.bits) == OWNERS
        and len(x.labels) == ASSIGNMENTS
        and len(np.unique(x.components)) == COMPONENTS,
        "unknown diagnostic size",
    )
    return x
