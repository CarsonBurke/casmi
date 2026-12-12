"""Guard the physical TRAIN inputs of a fresh producer and all its parents.

Use paths relative to the project root. A role file is a sorted subset of
scan_owner.u32le, prior to reindexing. Sample from Prefit.pairs and validate
observations before transformation. Parent pins must come from the consumer's
trusted release, never from next to the model being opened.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import panel_allowlist as train

SCHEMA = "casmi.board.producer.v1"
ROLES = frozenset({"fit", "selection", "calibration", "donor", "reference", "negative", "prior"})


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _digest(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "missing SHA-256")
    return value


def _measurements():
    from scripts.discovery.panel_spectra import RECEIPT_SHA, RELEASE

    with RELEASE.open("rb") as f:
        _require(hashlib.file_digest(f, "sha256").hexdigest() == RECEIPT_SHA, "changed TRAIN measurements")
    return _digest(RECEIPT_SHA)


def _path(value):
    _require(isinstance(value, (str, Path)), "invalid input path")
    path = Path(value)
    _require(
        path.parts
        and not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == str(value)
        and path.resolve() == Path.cwd() / path
        and not path.is_symlink(),
        f"noncanonical or aliased file {value}",
    )
    return path


def _identity(path):
    _require(_path(path).is_file(), f"missing file {path}")
    info = path.stat()
    _require(info.st_nlink == 1 and info.st_size, f"aliased or empty file {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class Parent:
    artifact: Path
    receipt: Path
    receipt_sha256: str

    def reference(self):
        return dict(
            artifact=str(_path(self.artifact)),
            receipt=str(_path(self.receipt)),
            receipt_sha256=_digest(self.receipt_sha256),
        )


class _Graph:
    """Each distinct ancestor is checked once, including across a diamond."""

    def __init__(self, metadata_sha256, structures_sha256):
        self.allowed = train.Allowlist()
        self.sources = dict(metadata_sha256=metadata_sha256, structures_sha256=structures_sha256)
        pair = self.allowed.pairs[:1]
        self.allowed.require_pairs(pair[:, 0], pair[:, 1], **self.sources)
        self.context = dict(plan=train.LOCK, pairs=train.PAIRS_SHA, spectra=_measurements(), **self.sources)
        self.files = {}
        self.digests = {}
        self.visiting = set()
        self.done = {}
        self.products = set()

    def claim(self, path, kind):
        identity = _identity(path)
        _require(self.files.setdefault(path, (kind, identity)) == (kind, identity), f"changed file {path}")

    def unchanged(self):
        for path, (_, identity) in self.files.items():
            _require(_identity(path) == identity, f"changed file {path}")

    def file(self, path, kind):
        path = _path(path)
        self.claim(path, kind)
        if path not in self.digests:
            with path.open("rb") as f:
                self.digests[path] = hashlib.file_digest(f, "sha256").hexdigest()
        digest = self.digests[path]
        if kind == "output":
            _require(digest not in self.products, f"duplicate producer output {path}")
            self.products.add(digest)
        return dict(file=str(path), sha256=digest)

    def role(self, path, name, keep):
        path = _path(path)
        self.claim(path, "role")
        if path in self.digests and keep is None:
            return dict(file=str(path), sha256=self.digests[path])
        limit = train.SCANS * 8
        with path.open("rb") as f:
            raw = f.read(limit + 1)
        _require(len(raw) <= limit and len(raw) % 8 == 0, "malformed physical role")
        rows = np.frombuffer(raw, dtype="<u4").reshape(-1, 2)
        _require(np.all(rows[1:, 0] > rows[:-1, 0]), "unsorted or repeated role scan")
        self.allowed.require_pairs(rows[:, 0], rows[:, 1], **self.sources)
        if keep is not None:
            keep[name] = rows
        self.digests[path] = hashlib.sha256(raw).hexdigest()
        return dict(file=str(path), sha256=self.digests[path])

    def inputs(self, producer, roles, parents, keep=None):
        _require(type(roles) is dict and set(roles) <= ROLES, "unknown physical role")
        _require(roles or parents, "producer without training lineage")
        role_files = {k: self.role(path, k, keep) for k, path in roles.items()}
        self.verify(parents)
        return dict(
            schema=SCHEMA,
            train=self.context,
            producer=self.file(producer, "producer"),
            roles=role_files,
            parents={k: v.reference() for k, v in parents.items()},
            allow_evaluation=False,
            allow_promotion=False,
        )

    def verify(self, parents):
        _require(type(parents) is dict, "named parents required")
        hashes = {}
        for name, ref in parents.items():
            _require(type(name) is str and re.fullmatch("[a-z][a-z0-9_-]*", name), "invalid parent role")
            _require(type(ref) is Parent, "expected a pinned Parent")
            hashes[name] = self.visit(ref)
        _require(len(set(hashes.values())) == len(hashes), "duplicate direct parent")
        return hashes

    def visit(self, ref):
        expected = ref.reference()
        path = Path(expected["receipt"])
        _require(path not in self.visiting, "cycle in producer ancestry")
        if path in self.done:
            pin, digest = self.done[path]
            _require(expected == pin, "conflicting ancestry pins")
            return digest
        self.visiting.add(path)
        self.claim(path, "receipt")
        raw = path.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == ref.receipt_sha256, f"changed parent receipt {path}")
        try:
            doc = json.loads(raw)
            parents = {k: Parent(**v) for k, v in doc["parents"].items()}
            roles = {k: v["file"] for k, v in doc["roles"].items()}
            inputs = self.inputs(doc["producer"]["file"], roles, parents)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed parent receipt {path}") from exc
        output = self.file(ref.artifact, "output")
        _require(_encode(dict(inputs, output=output)) == raw, f"wrong ancestry or output {path}")
        self.visiting.remove(path)
        self.done[path] = expected, output["sha256"]
        return output["sha256"]


def verify(parents: dict[str, Parent], *, metadata_sha256: str, structures_sha256: str) -> dict[str, str]:
    """Check a consumer's complete parent map and return the artifact hashes by role."""
    _require(parents, "missing producer pins")
    graph = _Graph(metadata_sha256, structures_sha256)
    hashes = graph.verify(parents)
    graph.unchanged()
    return hashes


class Prefit:
    def __init__(self, graph, producer, output, roles, parents):
        self._graph = graph
        self._output = _path(output)
        _require(not self._output.exists(), "output already exists")
        self._rows = {}
        self._observed = set()
        self._failed = False
        self._inputs = _encode(graph.inputs(producer, roles, parents, self._rows))
        graph.unchanged()

    @property
    def input_sha256(self) -> str:
        return hashlib.sha256(self._inputs).hexdigest()

    def pairs(self, role: str) -> np.ndarray:
        """Immutable physical order before batching, masking or internal relabeling."""
        _require(role in self._rows, "undeclared role")
        return self._rows[role].view()

    def require_pairs(self, role: str, scans: np.ndarray, mol_ids: np.ndarray) -> None:
        """Reject any draw outside its declared role, even if authorized for other roles."""
        try:
            self._check_pairs(role, scans, mol_ids)
        except Exception:
            # A caught draw error must never turn into quiet filtering of a training batch.
            self._failed = True
            raise
        self._observed.add(role)

    def _check_pairs(self, role, scans, mol_ids):
        self._graph.allowed.require_pairs(scans, mol_ids, **self._graph.sources)
        allowed = self.pairs(role)[:, 0]
        indices = np.searchsorted(allowed, scans.astype("<u4", copy=False))
        _require(
            np.all(indices < len(allowed)) and np.array_equal(allowed[indices], scans),
            f"scan outside {role}",
        )

    def seal(self, receipt: Path) -> Parent:
        """Check for input drift since admission and bind the fresh product without overwrite."""
        path = _path(receipt)
        _require(not self._failed, "physical role check failed")
        _require(self._observed == self._rows.keys(), "missing physical role checks")
        _require(_measurements() == self._graph.context["spectra"], "changed TRAIN measurements")
        output = self._graph.file(self._output, "output")
        self._graph.unchanged()
        raw = _encode(dict(json.loads(self._inputs), output=output))
        with path.open("xb") as f:
            f.write(raw)
        return Parent(self._output, path, hashlib.sha256(raw).hexdigest())


def preflight(
    *,
    producer: Path,
    output: Path,
    roles: dict[str, Path],
    parents: dict[str, Parent],
    metadata_sha256: str,
    structures_sha256: str,
    expected_input_sha256: str | None = None,
) -> Prefit:
    """Check declared roles and inherited evidence before a producer starts."""
    graph = _Graph(metadata_sha256, structures_sha256)
    result = Prefit(graph, producer, output, roles, parents)
    if expected_input_sha256 is not None:
        _require(result.input_sha256 == _digest(expected_input_sha256), "changed input plan")
    return result
