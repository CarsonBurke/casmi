"""Family-isolated producer fits and complete out-of-fold dispatch on TRAIN.

The receiver is for producing new features only. An optional selector can
choose this producer, but neither fold can occur in any upstream training
role, including selection, donors, calibration, references or a warm start.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_inner_folds as folds
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_training as training

ASSIGNMENT_SHA = "f18a9e08c98d84fe280b95b2418c6b357ff0b0cb6973ff5fb7a488c00f466a6c"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _allocation():
    allocation = folds.Allocation()
    _require(allocation.sha256 == ASSIGNMENT_SHA, "changed family assignment")
    return allocation


@dataclass(frozen=True)
class Split:
    receiver: int
    selection: int | None = None

    def __post_init__(self):
        for value in (self.receiver,) if self.selection is None else (self.receiver, self.selection):
            _require(type(value) is int and 0 <= value < folds.COUNT, "invalid fold")
        _require(self.receiver != self.selection, "receiver used for selection")

    def rows(self):
        """Return sorted physical pairs. Only fit and selection are trainer inputs."""
        a = _allocation()
        other = [i for i in range(folds.COUNT) if i not in (self.receiver, self.selection)]
        result = dict(fit=a.rows(other), receiver=a.rows([self.receiver]))
        if self.selection is not None:
            result["selection"] = a.rows([self.selection])
        return result


def _pin(split, training_sha256):
    _require(type(split) is Split, "expected a declared split")
    binding = dict(
        schema="casmi.board.inner.v1",
        assignment=ASSIGNMENT_SHA,
        training=training_sha256,
        receiver=split.receiver,
        selection=split.selection,
        wrapper=training._sha(Path(__file__)),
        allocation=training._sha(Path(folds.__file__)),
    )
    return hashlib.sha256(ancestry._encode(binding)).hexdigest()


def plan_sha256(*, split: Split, **declaration):
    """Freeze this value independently for each receiving fold before training."""
    return _pin(split, training.plan_sha256(**declaration))


def _read(path, expected):
    raw = ancestry._path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, "changed ancestry input")
    return raw


class _Audit:
    """Check role scopes before dispatch. The existing guard authenticates model bytes."""

    def __init__(self, allocation):
        self.a = allocation
        self.roles = {}
        self.documents = {}
        self.visiting = set()
        self.exposures = {}

    def families(self, role):
        key = role["file"], role["sha256"]
        if key not in self.roles:
            raw = _read(*key)
            _require(0 < len(raw) <= self.a.pairs.nbytes and not len(raw) % 8, "malformed role")
            rows = np.frombuffer(raw, dtype="<u4").reshape(-1, 2)
            index = np.searchsorted(self.a.pairs[:, 0], rows[:, 0])
            _require(
                np.all(rows[1:, 0] > rows[:-1, 0])
                and np.all(index < len(self.a.pairs))
                and np.array_equal(self.a.pairs[index], rows),
                "wrong TRAIN pair",
            )
            owners = np.searchsorted(self.a.owners, rows[:, 1])
            mask = np.zeros(len(self.a.assignment), dtype=bool)
            mask[self.a.family[owners]] = True
            self.roles[key] = mask
        return self.roles[key]

    def document(self, parent):
        if parent not in self.documents:
            meta = json.loads(_read(parent.receipt, parent.receipt_sha256))
            _require(
                meta["schema"] == ancestry.SCHEMA and meta["output"]["file"] == str(parent.artifact),
                "wrong producer reference",
            )
            producer = meta["producer"]
            if producer["file"].endswith(".training.json"):
                recipe = json.loads(_read(producer["file"], producer["sha256"]))
                _require(
                    producer["file"] == str(parent.receipt) + ".training.json"
                    and recipe["schema"] == "casmi.board.training.v1"
                    and recipe["roles"] == meta["roles"]
                    and recipe["parents"] == meta["parents"]
                    and recipe["output"] == str(parent.artifact)
                    and recipe["receipt"] == str(parent.receipt),
                    "training recipe differs from producer",
                )
            self.documents[parent] = meta
        return self.documents[parent]

    def inherited(self, parent):
        if parent not in self.exposures:
            _require(parent not in self.visiting, "ancestry cycle")
            self.visiting.add(parent)
            sel, other = self.scopes(self.document(parent))
            self.visiting.remove(parent)
            self.exposures[parent] = sel | other
        return self.exposures[parent]

    def scopes(self, doc):
        selected = np.zeros(len(self.a.assignment), dtype=bool)
        used = np.zeros_like(selected)
        for role, binding in doc["roles"].items():
            if role == "selection":
                selected |= self.families(binding)
            else:
                used |= self.families(binding)
        for binding in doc["parents"].values():
            used |= self.inherited(ancestry.Parent(**binding))
        _require(not np.any(selected & used), "selection family used directly or by an ancestor")
        return selected, used

    def check(self, doc, split):
        selected, used = self.scopes(doc)
        assignment = self.a.assignment
        _require(not np.any((selected | used) & (assignment == split.receiver)), "receiver family exposed")
        if split.selection is None:
            _require(not selected.any(), "undeclared selection fold")
        else:
            _require(np.all(assignment[selected] == split.selection), "selection outside its fold")
            _require(not np.any(used & (assignment == split.selection)), "reserved selection fold exposed")


def fit(*, split: Split, expected_plan_sha256: str, train, **declaration) -> ancestry.Parent:
    """Reject contaminated ancestors before invoking the existing physical trainer."""
    recipe = training._recipe(**declaration)
    training_pin = hashlib.sha256(ancestry._encode(recipe)).hexdigest()
    _require(_pin(split, training_pin) == expected_plan_sha256, "changed inner plan")
    _Audit(_allocation()).check(recipe, split)
    return training.fit(train=train, expected_plan_sha256=training_pin, **declaration)


@dataclass(frozen=True)
class Route:
    model: ancestry.Parent
    artifact_sha256: str
    pairs: np.ndarray


def verify_oof(models: dict[Split, ancestry.Parent], *, expected_plans: dict[Split, str]) -> dict[int, Route]:
    """Verify independently pinned roots once, then route every acquisition to its own model."""
    _require(
        len(models) == folds.COUNT
        and models.keys() == expected_plans.keys()
        and all(type(s) is Split for s in models)
        and {s.receiver for s in models} == set(range(folds.COUNT)),
        "incomplete or repeated receiving fold",
    )
    allocation = _allocation()
    audit = _Audit(allocation)
    parents = {f"fold_{s.receiver}": p for s, p in models.items()}
    hashes = ancestry.verify(parents, **spectra.observed_sources())
    routes = {}
    for split, parent in models.items():
        meta = audit.document(parent)
        source = meta["producer"]
        _require(_pin(split, source["sha256"]) == expected_plans[split], "wrong model for receiving fold")
        _require(source["file"] == str(parent.receipt) + ".training.json", "missing training recipe")
        audit.check(meta, split)
        raw = allocation.rows([split.receiver]).tobytes()
        routes[split.receiver] = Route(
            parent, hashes[f"fold_{split.receiver}"], np.frombuffer(raw, dtype="<u4").reshape(-1, 2)
        )
    return routes
