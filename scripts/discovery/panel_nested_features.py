"""Issue label-blind teacher features, then join separately pinned TRAIN targets."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_nested as nested
from scripts.discovery import panel_training as training
from scripts.discovery.panel_nested import _require


def _digest(context, *arrays):
    h = hashlib.sha256(ancestry._encode(context))
    for a in arrays:
        _require(type(a) is np.ndarray and a.flags.c_contiguous and not a.dtype.hasobject, "invalid array")
        h.update(ancestry._encode([a.dtype.str, a.shape]))
        h.update(a)
    return h.hexdigest()


def _frozen(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class Scores:
    origin: str
    pairs: np.ndarray
    values: np.ndarray

    @property
    def sha256(self):
        return _digest(self.origin, self.pairs, self.values)


@dataclass(frozen=True)
class Matrix:
    receiver: int
    role: str
    pairs: np.ndarray
    values: np.ndarray
    owners: np.ndarray
    counts: np.ndarray
    keys: np.ndarray | None
    parents: MappingProxyType
    sha256: str

    def for_step(self, receiver: int, step: training.Step):
        """Align per-scan scores and one target per intact owner to a physical training step."""
        _require(
            self.keys is not None and step.role == self.role and receiver == self.receiver,
            "wrong training role or receiver",
        )
        b = step.batch
        index = np.searchsorted(self.pairs[:, 0], b.scan)
        _require(
            np.all(index < len(self.pairs))
            and np.array_equal(self.pairs[index], np.column_stack((b.scan, b.mol_id))),
            "unbound training rows",
        )
        owners, counts = np.unique(b.mol_id, return_counts=True)
        lookup = np.searchsorted(self.owners, owners)
        _require(
            len(owners)
            and np.array_equal(self.counts[lookup], counts)
            and np.array_equal(b.owner_offsets, training._offsets(counts))
            and np.array_equal(b.mol_id, np.repeat(owners, counts))
            and np.all((b.mol_id[1:] != b.mol_id[:-1]) | (b.scan[1:] > b.scan[:-1])),
            "partial or reordered owner",
        )
        return self.values[index], self.keys[lookup]


def target_pin(plan: nested.Plan, receiver, role, owners, keys) -> str:
    """Compute in the trusted label producer, independently of the scoring process."""
    _require(role in ("fit", "selection"), "receiver labels forbidden")
    return _digest([plan.sha256, receiver, role], owners, keys)


class Features:
    def __init__(self, teachers: nested.Teachers, *, producer: Path, score, columns: tuple[str, ...]):
        _require(
            type(columns) is tuple
            and columns
            and all(type(c) is str and c for c in columns)
            and len(set(columns)) == len(columns),
            "expected distinct feature names",
        )
        self.teachers = teachers
        self.producer = ancestry._path(producer)
        self.driver = training._sha(self.producer)
        source = inspect.getsourcefile(score)
        _require(source and training._sha(Path(source)) == self.driver, "different scoring implementation")
        self._score = score
        self.implementation = nested._hash([self.driver, score.__qualname__, training._sha(Path(__file__))])
        self.columns = columns

    def _check(self):
        self.teachers.check()
        _require(training._sha(self.producer) == self.driver, "changed score producer")

    def _origin(self, teacher, target):
        plan = self.teachers.plan
        plan._key(teacher)
        _require(
            type(target) is int and any(c.teacher == teacher and c.target == target for c in plan.cells),
            "wrong scoring target",
        )
        return nested._hash(
            dict(
                plan=plan.sha256,
                teacher=teacher,
                model=self.teachers.pins[teacher],
                target=target,
                producer=self.implementation,
                columns=self.columns,
            )
        )

    def _validate(self, part, origin, ordered):
        _require(type(part) is Scores and part.origin == origin, "wrong teacher, target or feature schema")
        _require(
            type(part.pairs) is np.ndarray
            and part.pairs.dtype == ordered.dtype
            and np.array_equal(part.pairs, ordered),
            "incomplete or reordered target pairs",
        )
        values = part.values
        _require(
            type(values) is np.ndarray
            and values.dtype in (np.dtype("<f4"), np.dtype("<f8"))
            and values.shape == (len(ordered), len(self.columns))
            and np.all(np.isfinite(values)),
            "invalid teacher features",
        )

    def issue(self, teacher: nested.Teacher, target: int) -> Scores:
        """The scorer returns its actual physical rows and dense per-scan features."""
        self._check()
        origin = self._origin(teacher, target)
        rows = self.teachers.plan.rows(target)
        observed, values = self._score(self.teachers.models[teacher], _frozen(rows))
        self._check()
        part = Scores(origin, observed, values)
        self._validate(part, origin, rows)
        return Scores(origin, _frozen(observed), _frozen(values))

    def assemble(
        self,
        receiver,
        role,
        parts: dict[int, Scores],
        *,
        expected_scores: dict[int, str],
        targets=None,
        expected_targets=None,
    ) -> Matrix:
        """Build exactly one ranker role in scan order. Receiver targets are never accepted."""
        self._check()
        plan = self.teachers.plan
        routes = plan.targets(receiver, role)
        _require(
            all(type(k) is int for k in (*parts, *expected_scores))
            and parts.keys() == expected_scores.keys() == routes.keys(),
            "wrong target menu",
        )
        pairs = plan.ranker_rows(receiver, role)
        values = None
        parents = {}
        for target, teacher in routes.items():
            part = parts[target]
            self._validate(part, self._origin(teacher, target), plan.rows(target))
            _require(part.sha256 == expected_scores[target], "changed signed scores")
            if values is None:
                values = np.empty((len(pairs), len(self.columns)), dtype=part.values.dtype)
            _require(values.dtype == part.values.dtype, "mixed feature precision")
            values[np.searchsorted(pairs[:, 0], part.pairs[:, 0])] = part.values
            parents[nested.name(teacher)] = self.teachers.models[teacher]
        owners, counts = np.unique(pairs[:, 1], return_counts=True)
        keys = None
        if role == "receiver":
            _require(targets is None and expected_targets is None, "receiver labels forbidden")
        else:
            _require(targets is not None and expected_targets, "missing signed owner targets")
            ids, labels = targets
            _require(
                target_pin(plan, receiver, role, ids, labels) == expected_targets
                and ids.dtype == owners.dtype
                and np.array_equal(ids, owners)
                and labels.dtype == np.dtype("S14")
                and labels.shape == owners.shape
                and len(np.unique(labels)) == len(owners),
                "wrong owner targets",
            )
            codes = labels.view(np.uint8)
            _require(np.all((codes >= 65) & (codes <= 90)), "malformed canonical key")
            keys = _frozen(labels)
        pin = _digest([plan.sha256, receiver, role, expected_scores, expected_targets], pairs, values)
        return Matrix(
            receiver,
            role,
            _frozen(pairs),
            _frozen(values),
            _frozen(owners),
            _frozen(counts),
            keys,
            MappingProxyType(parents),
            pin,
        )
