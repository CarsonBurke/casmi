"""Authenticated physical TRAIN targets. Use for_fit before constructing any model inputs.

Four presence channels are packed MSB-first. Features, class frequencies, negatives,
normalizers and calibration must all be restricted to the declared fit complement.
No learning occurs here and no scoring target lives in the structure pack.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.chem import ELEMENT_MASSES, ELEMENTS
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_ancestry as ancestry

ROOT = Path("data/tmp/discovery_refit_structure_20261211")
RECEIPT_SHA = "73a914f256f883e4a37cfead018570a40784c17dfb6def3f520c51fa734bbc79"
PLAN = "a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0"
CHANNELS = ("morgan2-2048", "morgan3-4096", "atompair-2048", "torsion-1024")
WIDTH = 1152
FILES = ("bits.u8", "formula.i16le")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _contract():
    return dict(
        schema="casmi.discovery.refit-structure.v1",
        pairs=allowed.PAIRS_SHA,
        structures=allowed.STRUCTURES_SHA,
        plan=PLAN,
        owners=allowed.OWNERS,
        elements=list(ELEMENTS),
        masses=_sha(ELEMENT_MASSES),
        channels=list(CHANNELS),
        bitorder="big",
        allow_evaluation=False,
        allow_promotion=False,
    )


def _read(path, expected, limit):
    ancestry._identity(path)
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    _check(len(raw) <= limit and _sha(raw) == expected, "changed structural target bytes")
    return raw


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Structure:
    """Byte-backed values. A caller can reshape its own view only."""

    _owners: bytes
    _formula: bytes
    _bits: bytes
    _routes: tuple
    sha256: str
    fit_pairs_sha256: str | None = None

    @property
    def owners(self):
        return np.frombuffer(self._owners, "<u4")

    @property
    def formula(self):
        return np.frombuffer(self._formula, "<i2").reshape(-1, len(ELEMENTS))

    @property
    def mass(self):
        """Neutral monoisotopic mass of the target formula, never an observation."""
        mass = np.einsum("ij,j->i", self.formula, ELEMENT_MASSES, dtype=np.float64)
        mass.flags.writeable = False
        return mass

    @property
    def bits(self):
        return np.frombuffer(self._bits, np.uint8).reshape(-1, WIDTH)

    @property
    def morgan(self):
        return self.bits[:, :256]

    @property
    def r3(self):
        return self.bits[:, 256:768]

    @property
    def pair(self):
        return self.bits[:, 768:1024]

    @property
    def torsion(self):
        return self.bits[:, 1024:]

    def for_fit(self, rows, *, teacher=None):
        """Only a complete, signed physical fit complement in sorted scan order."""
        _check(self.fit_pairs_sha256 is None, "already projected")
        _check(
            type(rows) is np.ndarray
            and rows.dtype == np.dtype("<u4")
            and rows.ndim == 2
            and rows.shape[1] == 2
            and 0 < len(rows) <= allowed.SCANS,
            "expected TRAIN scan and owner pairs",
        )
        if teacher is not None:
            _check(type(teacher) is tuple and all(type(t) is int for t in teacher), "invalid teacher")
        snap = rows.tobytes()
        pin = _sha(snap)
        authorized = [route for route in self._routes if route[0] == pin]
        _check(
            len(authorized) == 1 and (teacher is None or authorized[0][1] == teacher),
            "wrong teacher or incomplete fit complement",
        )
        selected = np.unique(np.frombuffer(snap, "<u4").reshape(-1, 2)[:, 1])
        idx = np.searchsorted(self.owners, selected)
        _check(
            np.all(idx < len(self.owners))
            and np.array_equal(self.owners[idx], selected)
            and _sha(selected) == authorized[0][2],
            "fit owners changed",
        )
        return Structure(
            selected.tobytes(), self.formula[idx].tobytes(), self.bits[idx].tobytes(), (), self.sha256, pin
        )


def _open(root, sha):
    _check(
        not root.is_symlink() and {p.name for p in root.iterdir()} == {"receipt.json", *FILES},
        "wrong target bundle",
    )
    meta = json.loads(_read(root / "receipt.json", sha, 65536))
    _check(meta["contract"] == _contract() and set(meta["files"]) == set(FILES), "wrong structural contract")
    owners = np.unique(allowed.Allowlist().pairs[:, 1])
    _check(len(owners) == allowed.OWNERS and _sha(owners) == meta["owner_sha256"], "wrong target order")
    routes = tuple((s["pairs"], tuple(s["teacher"]), s["owners"]) for s in meta["routes"])
    _check(
        len(routes) == len({r[0] for r in routes}) == len({r[1] for r in routes}) == 15,
        "incomplete teacher pins",
    )
    bits, formula = (
        _read(root / name, meta["files"][name], size)
        for name, size in zip(FILES, (len(owners) * WIDTH, len(owners) * len(ELEMENTS) * 2), strict=True)
    )
    _check(
        len(bits) == len(owners) * WIDTH and len(formula) == len(owners) * len(ELEMENTS) * 2,
        "wrong target dimensions",
    )
    view = Structure(owners.tobytes(), formula, bits, routes, sha)
    _check(
        (view.formula >= 0).all()
        and (view.formula.sum(1) > 0).all()
        and view.morgan.any(1).all()
        and view.r3.any(1).all(),
        "incomplete TRAIN structure targets",
    )
    return view, meta


def load(sha=None):
    """Require agreement with the separately released TRAIN owner → target projection."""
    _check(RECEIPT_SHA and (sha is None or sha == RECEIPT_SHA), "untrusted structural receipt")
    data, meta = _open(ROOT, RECEIPT_SHA)
    from scripts.discovery import panel_targets

    targets = panel_targets.load()
    _check(
        targets.sha256 == panel_targets.RECEIPT_SHA
        and targets.owners.dtype == data.owners.dtype
        and np.array_equal(targets.owners, data.owners)
        and targets.smiles.dtype == np.dtype("S157")
        and targets.smiles.shape == data.owners.shape
        and _sha(np.ascontiguousarray(targets.smiles)) == meta["smiles_sha256"],
        "independent TRAIN target alignment failed",
    )
    return data
