"""Nested, complete-family training routes for one fixed teacher recipe.

Each teacher key lists every excluded fold. In particular, cells (r, t)
and (t, r) share weights only when the complete exclusions agree. Separate
teacher recipes have separate plans and external pins.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_training as training

FOLDS = tuple(range(inner.folds.COUNT))
Teacher = tuple[int, ...]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(value):
    return hashlib.sha256(ancestry._encode(value)).hexdigest()


def name(teacher):
    return "teacher_excluding_" + "_".join(map(str, teacher))


@dataclass(frozen=True, slots=True)
class Cell:
    receiver: int
    target: int
    role: str
    teacher: Teacher


@dataclass(frozen=True, slots=True, eq=False)
class _Axes:
    """Keep immutable bytes, returning fresh array headers even for private checks."""

    _pairs: bytes
    _owners: bytes
    _family: bytes
    _assignment: bytes
    _scan_fold: bytes

    @property
    def pairs(self):
        return np.frombuffer(self._pairs, "<u4").reshape(-1, 2)

    @property
    def owners(self):
        return np.frombuffer(self._owners, "<u4")

    @property
    def family(self):
        return np.frombuffer(self._family, np.intp)

    @property
    def assignment(self):
        return np.frombuffer(self._assignment, np.uint8)

    @property
    def scan_fold(self):
        return np.frombuffer(self._scan_fold, np.uint8)

    def rows(self, selected):
        return self.pairs[np.isin(self.scan_fold, selected)]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Plan:
    _selectors: tuple[int | None, ...]
    _a: _Axes = field(repr=False)
    sha256: str

    def __init__(self, splits=None):
        if splits is None:
            splits = tuple(inner.Split(i) for i in FOLDS)
        _require(
            type(splits) is tuple
            and all(type(s) is inner.Split for s in splits)
            and tuple(s.receiver for s in splits) == FOLDS,
            "need ordered outer splits",
        )
        a = inner._allocation()
        axes = _Axes(
            a.pairs.tobytes(),
            a.owners.tobytes(),
            a.family.astype(np.intp, copy=False).tobytes(),
            a.assignment.tobytes(),
            a.scan_fold.tobytes(),
        )
        selectors = tuple(s.selection for s in splits)
        digest = _hash(
            dict(
                schema="casmi.board.nested.v1",
                allocation=a.sha256,
                selectors=selectors,
                source=training._sha(Path(__file__)),
            )
        )
        object.__setattr__(self, "_selectors", selectors)
        object.__setattr__(self, "_a", axes)
        object.__setattr__(self, "sha256", digest)

    @property
    def splits(self):
        return tuple(inner.Split(i, self._selectors[i]) for i in FOLDS)

    @property
    def cells(self):
        return tuple(self._cell(s, t) for s in self.splits for t in FOLDS)

    @property
    def teachers(self):
        return tuple(sorted({c.teacher for c in self.cells}))

    @staticmethod
    def _cell(split, target):
        omitted = {split.receiver, target}
        if split.selection is not None:
            omitted.add(split.selection)
        role = "receiver" if target == split.receiver else "selection" if target == split.selection else "fit"
        return Cell(split.receiver, target, role, tuple(sorted(omitted)))

    def targets(self, receiver: int, role: str):
        _require(type(receiver) is int and receiver in FOLDS, "invalid receiver")
        split = inner.Split(receiver, self._selectors[receiver])
        expected = (self._cell(split, t) for t in FOLDS)
        cells = {c.target: c.teacher for c in expected if c.role == role}
        _require(cells, "undeclared ranker role")
        return cells

    def rows(self, target: int):
        _require(type(target) is int and target in FOLDS, "invalid target")
        return self._a.rows([target])

    def ranker_rows(self, receiver: int, role: str):
        return self._a.rows(tuple(self.targets(receiver, role)))

    def fit_rows(self, teacher: Teacher):
        self._key(teacher)
        return self._a.rows([i for i in FOLDS if i not in teacher])

    def _key(self, teacher):
        _require(
            type(teacher) is tuple and all(type(i) is int for i in teacher) and teacher in self.teachers,
            "unregistered teacher",
        )

    def _pin(self, teacher, training_sha):
        self._key(teacher)
        return _hash(
            dict(
                plan=self.sha256,
                excluded=teacher,
                physical=inner._pin(inner.Split(teacher[0]), training_sha),
            )
        )

    def plan_sha256(self, teacher, **declaration):
        return self._pin(teacher, training.plan_sha256(**declaration))

    def _check(self, teacher, doc, audit):
        # A clean direct fit does not clear a warm start or a selected teacher.
        self._key(teacher)
        selected, inherited = audit.scopes(doc)
        _require(not selected.any(), "expected a fixed teacher without direct selection")
        _require(not np.any(inherited & np.isin(self._a.assignment, teacher)), "excluded family in teacher")
        _require(
            doc["roles"].get("fit", {}).get("sha256") == hashlib.sha256(self.fit_rows(teacher)).hexdigest(),
            "teacher requires the exact training complement",
        )

    def fit(self, teacher, *, expected_plan_sha256, train, **declaration):
        recipe = training._recipe(**declaration)
        pin = _hash(recipe)
        _require(self._pin(teacher, pin) == expected_plan_sha256, "changed nested plan")
        self._check(teacher, recipe, inner._Audit(self._a))
        return training.fit(expected_plan_sha256=pin, train=train, **declaration)

    def verify(self, models, *, expected_plans):
        """Authenticate every model once and recheck the exclusion closure at consumption."""
        _require(set(models) == set(expected_plans) == set(self.teachers), "incomplete teacher bank")
        models = MappingProxyType(dict(models))
        for key in (*models, *expected_plans):
            self._key(key)
        graph = ancestry._Graph(**spectra.observed_sources())
        hashes = graph.verify({name(k): p for k, p in models.items()})
        audit = inner._Audit(self._a)
        pins = {}
        policies = set()
        for teacher in self.teachers:
            parent = models[teacher]
            doc = audit.document(parent)
            source = doc["producer"]
            _require(source["file"] == str(parent.receipt) + ".training.json", "unverified recipe")
            _require(self._pin(teacher, source["sha256"]) == expected_plans[teacher], "wrong nested model")
            self._check(teacher, doc, audit)
            recipe = json.loads(inner._read(source["file"], source["sha256"]))
            policies.add(
                _hash(
                    dict(
                        driver=recipe["driver"]["sha256"],
                        code=recipe["code"],
                        wrapper=recipe["wrapper"],
                        schedule=recipe["schedule"],
                        parents=sorted(recipe["parents"]),
                    )
                )
            )
            pins[teacher] = _hash(
                dict(
                    plan=expected_plans[teacher], receipt=parent.receipt_sha256, output=hashes[name(teacher)]
                )
            )
        _require(len(policies) == 1, "mixed teacher recipes")
        graph.unchanged()
        references = tuple(model.reference() for model in models.values())

        def check():
            graph.unchanged()
            _require(
                tuple(model.reference() for model in models.values()) == references, "changed teacher pin"
            )

        return Teachers(self, models, MappingProxyType(pins), check)


@dataclass(frozen=True, slots=True)
class Teachers:
    plan: Plan
    models: MappingProxyType
    pins: MappingProxyType
    check: Callable[[], None] = field(repr=False)


def counts(plan):
    """Exercise real pair projection without materializing any persistent components."""
    n = {i: len(plan.rows(i)) for i in FOLDS}
    sizes = {}
    for k in plan.teachers:
        size = len(plan.fit_rows(k))
        _require(size == sum(n[i] for i in FOLDS if i not in k), "incomplete complement")
        sizes[k] = size
    for i in FOLDS:
        roles = {c.role for c in plan.cells if c.receiver == i}
        seen = np.zeros(len(plan._a.pairs), dtype=np.uint8)
        for role in roles:
            rows = plan.ranker_rows(i, role)
            pos = np.searchsorted(plan._a.pairs[:, 0], rows[:, 0])
            _require(np.all(np.diff(pos) > 0) and np.array_equal(plan._a.pairs[pos], rows), "wrong pair")
            seen[pos] += 1
        _require(np.all(seen == 1), "missing or repeated role row")
    return dict(
        plan_sha256=plan.sha256,
        cells=len(plan.cells),
        distinct_teachers=len(sizes),
        naive_fit_pairs=sum(sizes[c.teacher] for c in plan.cells),
        shared_fit_pairs=sum(sizes.values()),
        roles={
            role: sum(n[c.target] for c in plan.cells if c.role == role)
            for role in ("fit", "selection", "receiver")
        },
        global_oof_exposed_cells=sum(c.target != c.receiver for c in plan.cells),
        nested_exposed_cells=sum(
            c.receiver not in c.teacher or c.target not in c.teacher for c in plan.cells
        ),
    )


if __name__ == "__main__":
    from casmi import usage

    print(json.dumps(counts(Plan())))
    print(json.dumps(counts(Plan(tuple(inner.Split(i, (i + 1) % len(FOLDS)) for i in FOLDS)))))
    print(usage.process())
