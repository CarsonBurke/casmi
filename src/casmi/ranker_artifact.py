"""Durable LightGBM fold ensembles, independent of optional out-of-fold evaluation.

A fit claims its directory with a content receipt before training. Each finished fold is published
atomically with its digest, so a failed fit can reuse completed folds only under the same contract.
The final manifest marks a complete inference ensemble; a directory of partial weights is never an
inference model. Existing unmanaged fold directories can still be read, but cannot be resumed or
silently adopted as a new fit.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import lightgbm as lgb

from casmi.receipt import file_digest, require, write

FORMAT = "casmi.ranker.v1"
CONTRACT = "contract.json"
MANIFEST = "manifest.json"
_FOLD = re.compile(r"fold(0|[1-9][0-9]*)\.txt")


def _sync(path: Path) -> None:
    """Persist the published bytes and directory entry before reporting completion."""
    with path.open("rb") as file:
        os.fsync(file.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"invalid ranker artifact metadata: {path}") from e
    if not isinstance(value, dict):
        raise ValueError(f"invalid ranker artifact metadata: {path}")
    return value


def _contract(path: Path) -> dict[str, Any]:
    contract = _read(path / CONTRACT)
    folds, names = contract.get("folds"), contract.get("features")
    if (contract.get("format") != FORMAT or type(folds) is not int or folds < 1
            or not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names) or not isinstance(contract.get("receipt"), dict)):
        raise ValueError(f"invalid ranker artifact contract: {path / CONTRACT}")
    return contract


def _record(path: Path, fold: int, names: list[str]) -> dict[str, Any]:
    record = _read(path / f"fold{fold}.json")
    model = path / f"fold{fold}.txt"
    if record.get("fold") != fold or record.get("features") != names:
        raise ValueError(f"ranker fold metadata disagrees with contract: {model}")
    if not model.is_file() or record.get("model") != file_digest(model):
        raise ValueError(f"ranker fold is missing or has changed: {model}")
    return record


def _check_files(path: Path, folds: int) -> None:
    expected = {f"fold{f}.txt" for f in range(folds)}
    found = {f.name for f in path.glob("fold*.txt")}
    if found != expected:
        raise ValueError(f"incomplete ranker ensemble in {path}: missing {sorted(expected - found)}, "
                         f"unexpected {sorted(found - expected)}")


class RankerArtifact:
    """A resumable fit with immutable inputs/settings/code, fold count and feature order.

    Call ``save_fold`` as soon as each fold finishes, then ``complete`` before doing optional scoring.
    Different folds may finish concurrently, and identical overlapping retries reuse completed
    folds. Existing completed folds are immutable. A crash between a model and its sidecar leaves an uncommitted fold, which
    ``load_fold`` returns as missing and a resumed fit may recompute.
    """

    def __init__(self, path: Path, made: Mapping[str, Any], folds: int, features: Sequence[str]):
        self.path = Path(path)
        self.contract = {"format": FORMAT, "folds": folds, "features": list(features), "receipt": dict(made)}
        # Canonicalise exactly as receipt.require serialises its input (e.g. Paths become strings).
        self.contract = json.loads(json.dumps(self.contract, default=str, allow_nan=False))
        if (type(folds) is not int or folds < 1 or not features or len(set(features)) != len(features)
                or not all(isinstance(n, str) for n in features)):
            raise ValueError("a ranker artifact needs a positive fold count and unique feature names")
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / CONTRACT).exists() and any(self.path.glob("fold*")):
            raise ValueError(f"cannot resume unmanaged ranker weights in {self.path}; choose a new directory")
        require(self.path / CONTRACT, self.contract)
        _sync(self.path / CONTRACT)
        self.folds = folds
        self.features = list(features)

    def _index(self, fold: int) -> None:
        if type(fold) is not int or not 0 <= fold < self.folds:
            raise ValueError(f"fold must be in 0..{self.folds - 1}: {fold}")

    def load_fold(self, fold: int) -> lgb.Booster | None:
        """The verified completed fold, or None if its atomic sidecar was never published."""
        self._index(fold)
        if not (self.path / f"fold{fold}.json").exists():
            return None
        _record(self.path, fold, self.features)
        booster = lgb.Booster(model_file=str(self.path / f"fold{fold}.txt"))
        if booster.feature_name() != self.features:
            raise ValueError(f"ranker fold {fold} has other features: {self.path}")
        return booster

    @contextmanager
    def _publication(self):
        # Multiple same-contract retries may overlap. Only publication is serialised; distinct fold
        # training remains concurrent and long-running fitting never owns this short filesystem lock.
        with (self.path / ".publication.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def save_fold(self, fold: int, booster: lgb.Booster) -> None:
        """Publish this fold atomically; an identical concurrent retry reuses the committed weights."""
        self._index(fold)
        if booster.feature_name() != self.features:
            raise ValueError(f"ranker fold {fold} has other features: {self.path}")
        fd, name = tempfile.mkstemp(dir=self.path, prefix=f".fold{fold}.", suffix=".tmp")
        os.close(fd)
        staged = Path(name)
        try:
            booster.save_model(str(staged))
            with staged.open("rb") as file:
                os.fsync(file.fileno())
            digest = file_digest(staged)
            with self._publication():
                if (self.path / f"fold{fold}.json").exists():
                    existing = _record(self.path, fold, self.features)
                    if existing["model"] != digest:
                        raise FileExistsError(f"ranker fold {fold} is already committed with other weights in {self.path}")
                    return
                staged.replace(self.path / f"fold{fold}.txt")
                write(self.path / f"fold{fold}.json", {"fold": fold, "features": self.features, "model": digest})
                _sync(self.path / f"fold{fold}.json")
        finally:
            staged.unlink(missing_ok=True)

    def complete(self) -> None:
        """Publish the inference manifest only after every declared fold is present."""
        with self._publication():
            _check_files(self.path, self.folds)
            records = [_record(self.path, f, self.features) for f in range(self.folds)]
            write(self.path / MANIFEST, {"format": FORMAT, "contract": file_digest(self.path / CONTRACT),
                                         "folds": records})
            _sync(self.path / MANIFEST)


def load_boosters(path: Path, *, allow_legacy: bool = True) -> list[lgb.Booster]:
    """Load a complete, integrity-checked ensemble in numeric fold order.

    Legacy directories have no provenance/integrity claim. For existing frozen release weights only,
    accepting them preserves their inference behavior while rejecting gaps and inconsistent features.
    Newly managed directories require a complete manifest even when some fold files are present.
    """
    path = Path(path)
    if (path / CONTRACT).exists() or (path / MANIFEST).exists() or any(path.glob("fold*.json")):
        contract = _contract(path)
        manifest = _read(path / MANIFEST)
        if manifest.get("format") != FORMAT or manifest.get("contract") != file_digest(path / CONTRACT):
            raise ValueError(f"ranker manifest disagrees with contract: {path}")
        _check_files(path, contract["folds"])
        records = [_record(path, f, contract["features"]) for f in range(contract["folds"])]
        if manifest.get("folds") != records:
            raise ValueError(f"ranker manifest disagrees with fold metadata: {path}")
        files = [path / f"fold{f}.txt" for f in range(contract["folds"])]
        expected = contract["features"]
    else:
        if not allow_legacy:
            raise ValueError(f"ranker has no completion manifest: {path}")
        files = list(path.glob("fold*.txt"))
        indices = [_FOLD.fullmatch(f.name) for f in files]
        if not files or not all(indices):
            raise ValueError(f"invalid legacy ranker fold files: {path}")
        _check_files(path, len(files))
        files = [path / f"fold{f}.txt" for f in range(len(files))]
        expected = None
    boosters = [lgb.Booster(model_file=str(f)) for f in files]
    expected = boosters[0].feature_name() if expected is None else expected
    if any(b.feature_name() != expected for b in boosters):
        raise ValueError(f"ranker folds have inconsistent features: {path}")
    return boosters
