"""Immutable, role-local gather of site tensors for the issued physical menus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, rel_issue_release, rel_sites
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_sites_20261212")
SHAPE = (rel_sites.SITES, rel_sites.WIDTH)
ROWS = 262144


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    unique: np.memmap
    index: np.memmap
    menu: str
    sha256: str


def _header(role):
    require(role in rel_issue.POPULATION, "invalid site role")
    pin = getattr(rel_issue_release, role.upper(), "")
    require(len(pin) == 64, "unreleased menu")
    return dict(
        schema="casmi.discovery.rel-sites.v1",
        role=role,
        menu=pin,
        owners=rel_issue.POPULATION[role][0],
        positions=rel_issue.POPULATION[role][2],
        depth=rel_issue.DEPTH,
        shape=list(SHAPE),
        graph=rel_sites.GRAPH,
        generation=rel_sites.GENERATION,
        database=rel_sites.DATABASE,
        code={m.__name__: data.digest(m.__file__) for m in (rel_issue, rel_sites)},
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def _partition(sid):
    """Give padding a row even on menus with no padding. Verify every inversion."""
    require(sid.dtype == np.int32 and sid.ndim == 2 and np.all(sid >= -1), "invalid structure addresses")
    unique, back = np.unique(sid, return_inverse=True)
    index = back.reshape(sid.shape).astype("<i4")
    if len(unique) == 0 or unique[0] != -1:
        index += 1
        unique = np.r_[np.int32(-1), unique]
    require(
        np.array_equal(unique[index], sid) and (unique[1:] > unique[:-1]).all(),
        "misaligned packed drawing slots",
    )
    return unique, index


def _write(stage, sid):
    unique, index = _partition(sid)
    index.tofile(stage / "index")
    digest = hashlib.sha256()
    stats = Counter()
    with (stage / "unique").open("xb") as output:
        for first in range(0, len(unique), ROWS):
            rows = unique[first : first + ROWS]
            metrics = {}
            packed = rel_sites.read(rows, stats=metrics)
            require(
                metrics.pop("sites") == SHAPE[0]
                and packed.shape == (len(rows), *SHAPE)
                and packed.dtype == np.uint8
                and np.array_equal(packed[:, 0, 0] == 0, rows < 0),
                "bad packed drawing",
            )
            metrics.update(
                excess_24=int(np.count_nonzero(packed[:, 24, 0])),
                excess_32=int(np.count_nonzero(packed[:, 32, 0])),
            )
            stats.update(metrics)
            digest.update(packed)
            output.write(memoryview(packed))
            del packed
    require(stats["unique"] == len(unique) - 1 and stats["pad"] == 1, "incorrect distinct site count")
    return dict(
        count=len(unique),
        ordered_ids=data.sha(sid),
        distinct_ids=data.sha(unique),
        index=data.sha(index),
        unique=digest.hexdigest(),
        coverage=dict(stats),
    )


def publish(role, scope):
    header = _header(role)
    target = ROOT / role
    require(not target.exists() and not target.is_symlink(), "existing site inputs")
    menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
    require(
        menu.role == role
        and menu.sha256 == header["menu"]
        and menu.sid.shape == (header["owners"], header["depth"]),
        "different menu",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        doc = _write(stage, menu.sid)
        require(header == _header(role), "changed site packing code")
        doc.update(
            binding=header, elapsed=perf_counter() - start, process=usage.process(), scope=scope.report()
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(target)
    print(role, data.digest(target / "receipt.json"), json.dumps(doc, allow_nan=False))


def _load(root, pin, header):
    require(
        len(pin) == 64
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"index", "unique", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unreleased or aliased site inputs",
    )
    with (root / "receipt.json").open("rb") as f:
        raw = f.read(16385)
    require(len(raw) <= 16384 and hashlib.sha256(raw).hexdigest() == pin, "changed site receipt")
    doc = json.loads(raw)
    require(doc["binding"] == header and 0 < doc["count"] <= header["positions"] + 1, "different site role")

    def mapped(name, dtype, shape):
        with (root / name).open("rb") as f:
            stat = os.fstat(f.fileno())
            require(
                not stat.st_mode & 0o222
                and stat.st_size == np.prod(shape) * np.dtype(dtype).itemsize
                and hashlib.file_digest(f, "sha256").hexdigest() == doc[name],
                "changed site payload",
            )
            return np.memmap(f, dtype=dtype, mode="r", shape=shape)

    index = mapped("index", "<i4", (header["owners"], header["depth"]))
    unique = mapped("unique", "u1", (doc["count"], *SHAPE))
    require(
        not unique[0].any()
        and index.min() >= 0
        and index.max() < len(unique)
        and np.count_nonzero(index) == header["positions"],
        "bad gather map",
    )
    return Inputs(unique, index, header["menu"], pin)


def load(role):
    """Open a verified immutable role projection. Neither role imports the other's menus."""
    from scripts.discovery import rel_sites_release

    header = _header(role)
    require((ROOT / role).resolve() == Path.cwd() / ROOT / role, "noncanonical site path")
    return _load(ROOT / role, getattr(rel_sites_release, role.upper(), ""), header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=rel_issue.POPULATION)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.verify:
            x = load(args.role)
            print(args.role, x.sha256, x.unique.shape, x.index.shape, usage.process())
        else:
            publish(args.role, scope)
    print(scope.report())
