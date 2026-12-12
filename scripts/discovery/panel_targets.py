"""Canonical molecular targets for the authenticated prospective TRAIN roster.

Indices within this projection, physical owner IDs and drawn-graph rows are
three different namespaces. A fit must use the complement for its own teacher.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_nested as nested
from scripts.discovery import panel_nested_features as features
from scripts.discovery import panel_spectra as spectra

ROOT = Path("data/tmp/panel_targets_20261211")
RECEIPT_SHA = "c662d70045abe932a790137c155a7cee05e06c766e1e8865a8eef4178035e4fe"
GRAPH = "graph_drawn_a9_b3_387346d8e26b"
LAYOUT = dict(owners="<u4", keys="S14", smiles="S157", rows="<i8", family="<u4", fold="u1")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _receipt(payload):
    spec = dict(
        schema="casmi.board.train-targets.v1",
        allow_evaluation=False,
        allow_promotion=False,
        train_plan=allowed.LOCK,
        pairs=allowed.PAIRS_SHA,
        structures=allowed.STRUCTURES_SHA,
        spectra=spectra.RECEIPT_SHA,
        routes=inner.folds.source.MANIFEST,
        assignment=inner.ASSIGNMENT_SHA,
        graph=GRAPH,
        issuer=hashlib.sha256(Path(__file__).with_name("panel_targets_issue.py").read_bytes()).hexdigest(),
        owners=allowed.OWNERS,
        scans=allowed.SCANS,
        layout=LAYOUT,
        target="one cached metric key and exact library drawing per ascending physical owner",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    return (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()


def _validate(columns, owners):
    _require(set(columns) == set(LAYOUT), "changed target columns")
    for name, dtype in LAYOUT.items():
        a = columns[name]
        _require(a.shape == (allowed.OWNERS,) and a.dtype == np.dtype(dtype), "wrong target layout")
    _require(np.array_equal(columns["owners"], owners), "wrong TRAIN roster")
    codes = columns["keys"].view(np.uint8)
    _require(np.all((codes >= 65) & (codes <= 90)), "noncanonical target key")
    _require(np.all(columns["smiles"] != b"") and np.all(columns["rows"] >= 0), "missing drawing")
    for name in ("keys", "smiles", "rows"):
        _require(len(np.unique(columns[name])) == allowed.OWNERS, f"duplicate {name}")
    family, fold = columns["family"], columns["fold"]
    count = inner.folds.COUNT
    _require(
        np.array_equal(np.unique(fold), np.arange(count))
        and len(np.unique(family.astype(np.uint64) * count + fold)) == len(np.unique(family)),
        "bad family assignment",
    )


def _read(root):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"receipt.json", "targets.npz"}
        and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
        "wrong target package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == RECEIPT_SHA, "changed target receipt")
    payload = (root / "targets.npz").read_bytes()
    _require(raw == _receipt(payload), "changed targets or parent pins")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        columns = dict(archive)
    _validate(columns, np.unique(allowed.Allowlist().pairs[:, 1]))
    return MappingProxyType({k: v.tobytes() for k, v in columns.items()})


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class Targets:
    _data: MappingProxyType
    sha256: str

    def __init__(self):
        object.__setattr__(self, "_data", _read(ROOT))
        object.__setattr__(self, "sha256", RECEIPT_SHA)

    def _column(self, name):
        # A fresh header over immutable bytes prevents accidental shape or dtype changes.
        return np.frombuffer(self._data[name], LAYOUT[name])

    owners = property(lambda self: self._column("owners"))
    keys = property(lambda self: self._column("keys"))
    smiles = property(lambda self: self._column("smiles"))
    rows = property(lambda self: self._column("rows"))
    family = property(lambda self: self._column("family"))
    fold = property(lambda self: self._column("fold"))

    def indices(self, owner_ids):
        """Find physical owner IDs in caller order, including repeat acquisitions."""
        ids = np.asarray(owner_ids)
        _require(
            ids.ndim == 1 and ids.size and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < 2**32,
            "expected physical owner IDs",
        )
        index = np.searchsorted(self.owners, ids.astype("<u4", copy=False))
        _require(
            np.all(index < len(self.owners)) and np.array_equal(self.owners[index], ids),
            "owner outside TRAIN",
        )
        return index

    def _fit(self, pairs, excluded):
        fit = ~np.isin(self.fold, excluded)
        approved = allowed.Allowlist().pairs
        expected = approved[fit[self.indices(approved[:, 1])]]
        _require(np.array_equal(pairs, expected), "nonmatching fit projection")
        return np.flatnonzero(fit)

    def teacher(self, plan: nested.Plan, teacher: nested.Teacher):
        """Sorted target indices for a complete teacher fit, excluding all declared folds."""
        _require(type(plan) is nested.Plan, "expected nested plan")
        return self._fit(plan.fit_rows(teacher), teacher)

    def for_plan(self, plan: nested.Plan, receiver: int, role="fit"):
        """Signed kwargs for Features.assemble() on a ranker's fit rows only."""
        _require(type(plan) is nested.Plan and role == "fit", "only ranker fit labels")
        pairs = plan.ranker_rows(receiver, role)
        selector = plan.splits[receiver].selection
        idx = self._fit(pairs, (receiver,) if selector is None else (receiver, selector))
        owners = np.frombuffer(self.owners[idx].tobytes(), "<u4")
        keys = np.frombuffer(self.keys[idx].tobytes(), "S14")
        pin = features.target_pin(plan, receiver, role, owners, keys)
        return dict(targets=(owners, keys), expected_targets=pin)


def load() -> Targets:
    return Targets()
