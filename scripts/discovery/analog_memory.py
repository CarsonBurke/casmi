"""Read query-matched reference support over all physical candidates in a sealed menu."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numba
import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory_support as model
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import analog_memory_issue as measured
from scripts.discovery import (
    catalogue_replay,
    counterjoin_vocab,
    fit_projection,
    rel_bank_io,
    rel_issue,
    rel_issue_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

NEIGHBORS = dict(
    fit="82ea32ebc7b9fc1326cdd0658738c5bb21e16f67f1295593651992fe12a19e5a",
    receiver="5d5b30b38e0c50120f12a679784fd681461102a091cd44477fee8667c136ffa4",
)
ROOT = measured.ROOT / "drawing"
MAX_ROWS = 262144


@dataclass(frozen=True, slots=True, eq=False)
class Channels:
    role: str
    menu: str
    owners: np.ndarray
    values: np.ndarray
    names: tuple[str, ...]
    sha256: str


def columns(role):
    require(role in NEIGHBORS, "unknown query role")
    return dict(
        role=role,
        menu=getattr(rel_issue_release, role.upper()),
        neighbors=NEIGHBORS[role],
        population=rel_issue.POPULATION[role][0],
        depth=rel_issue.DEPTH,
        promotion=False,
    )


def header(role):
    return dict(
        **columns(role),
        schema="casmi.discovery.analog-drawing.v1",
        projection=fit_projection.RECEIPT_SHA,
        names=list(model.NAMES),
        controls=["displaced"],
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                counterjoin_vocab,
                measured,
                inputs,
                fit_projection,
                rel_issue,
                rel_bank_io,
                catalogue_replay,
                model,
            )
        },
        producer=data.digest(__file__),
    )


def read_release(root, spec, pin, *, controls=False):
    """Check contents before returning read-only model inputs or independent controls."""
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"values", "owners", "controls", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unsafe reference input",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed reference release")
    doc = json.loads(raw)
    require(doc["header"] == spec, "wrong model, query or menu")
    name = "controls" if controls else "values"
    labels = tuple(spec["controls" if controls else "names"])
    owners = np.frombuffer((root / "owners").read_bytes(), "<u4")
    require(
        owners.shape == (spec["population"],) and data.sha(owners) == doc["files"]["owners"], "bad owners"
    )
    shape = (len(owners), spec["depth"], len(labels))
    with (root / name).open("rb") as f:
        require(os.fstat(f.fileno()).st_size == int(np.prod(shape)) * 4, "wrong column size")
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["files"][name], "changed evidence")
        values = np.memmap(f, mode="r", dtype="<f4", shape=shape)
    return Channels(spec["role"], spec["menu"], owners, values, labels, pin)


def load(role, *, controls=False):
    """Fixed-role drawing support. Counterfactuals are never among the model channels."""
    from scripts.discovery import analog_memory_release

    spec = header(role)
    return read_release(ROOT / role, spec, getattr(analog_memory_release, role.upper()), controls=controls)


def publish(root, spec, menu, out, stats, scope):
    require(not root.exists() and not root.is_symlink(), "refusing to overwrite reference evidence")
    n = len(spec["names"])
    require(
        spec["menu"] == menu.sha256
        and menu.role == spec["role"]
        and menu.owners.dtype == np.uint32
        and out.dtype == np.float32
        and out.shape == (spec["population"], spec["depth"], n + len(spec["controls"])),
        "wrong evidence menu",
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "selection"
        stage.mkdir()
        menu.owners.tofile(stage / "owners")
        sums = {"owners": data.sha(menu.owners)}
        live = menu.valid
        for name, x in (("values", out[..., :n]), ("controls", out[..., n:])):
            digest = hashlib.sha256()
            with (stage / name).open("xb") as f:
                for first in range(0, len(menu.sid), 1024):
                    block = slice(first, first + 1024)
                    v = np.ascontiguousarray(x[block])
                    require(
                        np.isfinite(v).all()
                        and v.min() >= 0
                        and v.max() <= 1.00001
                        and not v[~live[block]].any(),
                        f"unbounded reference support or bad padding at {name} {first} range {v.min()}..{v.max()}",
                    )
                    digest.update(v)
                    require(f.write(memoryview(v)) == v.nbytes, "short write")
            sums[name] = digest.hexdigest()
        doc = dict(header=spec, profile=stats, files=sums, process=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Sealed", spec["role"], data.digest(root / "receipt.json"), flush=True)


def windows(bank):
    start = 0
    while start < len(bank.off) - 1:
        stop = max(start + 1, int(bank.off.searchsorted(bank.off[start] + MAX_ROWS, side="right")) - 1)
        yield start, stop
        start = stop


def displace(routes):
    """Cycle the *donor graph* within the same authorized partition, with no spectral rematch."""
    moved = np.full(len(routes), -1, np.int32)
    for r in (0, 1):
        ids = np.flatnonzero(routes == r)
        moved[ids] = np.roll(ids, len(ids) // 2)
    require(
        (routes[moved] == routes).all()
        and (moved != np.arange(len(routes))).all()
        and np.array_equal(np.sort(moved), np.arange(len(routes))),
        "invalid displaced donor control",
    )
    return moved


def references():
    owners, routes = inputs.groups()
    axis = np.frombuffer(counterjoin_vocab.column("owners"), "<u4")
    require(np.array_equal(axis, owners), "reference order differs")
    library = np.frombuffer(counterjoin_vocab.column("bits"), np.uint8).reshape(len(axis), model.WIDTH)
    return library, model.populations(library), displace(routes)


@contextmanager
def source(bank):
    if isinstance(bank.bits, np.memmap):
        _, doc = catalogue_replay._proof()
        with rel_bank_io.PackedReader(bank.bits) as reader:
            rel_bank_io._verify(reader.file, doc["bits"])
            yield reader.read
            rel_bank_io._verify(reader.file, doc["bits"])
    else:
        with rel_bank_io.open_readers(bank.bits) as readers:
            yield lambda start, target: rel_bank_io.direct(bank.bits, readers, start, target)


def stream(bank, ranges):
    # Scan into bounded, reused buffers. Yielding block i overlaps its
    # intersections with the descriptor transfer for the following block.
    slots = min(2, grant())
    size = max(bank.off[b] - bank.off[a] for a, b in ranges)
    storage = np.empty((slots, size, model.WIDTH), np.uint8)
    with source(bank) as read:

        def load(i):
            a, b = ranges[i]
            first = bank.off[a]
            dest = storage[i % slots, : bank.off[b] - first]
            read(first, dest)
            return a, b, dest

        if slots == 1:
            for i in range(len(ranges)):
                yield load(i)
        else:
            with ThreadPoolExecutor(max_workers=1) as worker:
                current = worker.submit(load, 0)
                for i in range(len(ranges)):
                    result = current.result()
                    if i + 1 < len(ranges):
                        current = worker.submit(load, i + 1)
                    yield result


def evaluate(menu, library, counts, moved, profile):
    # Read the same monotone packed ranges as the original scorer. Bound staging
    # by the number of structures in the physical pool, not by query count.
    root = menu.bits.bank
    role = menu.role
    neighbors = measured.load(role, NEIGHBORS[role])
    order = np.argsort(root.group, kind="stable")
    groups = root.group[order]
    ranges = list(windows(root))
    if profile:
        ranges = [ranges[len(ranges) // 4], ranges[3 * len(ranges) // 4]]
    values = np.zeros((*menu.sid.shape, len(model.NAMES) + 1), np.float32)
    reading = computing = 0.0
    total = live = rows = 0
    before = perf_counter()
    for a, b, block in stream(root, ranges):
        reading += perf_counter() - before
        first = root.off[a]
        ids = order[groups.searchsorted(a) : groups.searchsorted(b)]
        g = root.group[ids]
        sid = menu.sid[ids]
        offsets = root.off[g] - root.rep_start[g] - first
        pos = np.where(sid < 0, -1, sid + offsets[:, None]).astype(np.int32)
        middle = perf_counter()
        model.score_block(ids, pos, block, library, counts, neighbors.rows, neighbors.features, values, moved)
        computing += perf_counter() - middle
        live += int((sid >= 0).sum())
        total += len(ids)
        rows += len(block)
        if profile:
            check = menu.bits[ids[:4]]
            require(np.array_equal(check[sid[:4] >= 0], block[pos[:4][sid[:4] >= 0]]), "bad packing")
        before = perf_counter()
    if not profile:
        require(total == len(menu.sid) and live == rel_issue.POPULATION[role][2], "missing decisions")
    stats = dict(role=role, queries=total, positions=live, rows=rows, read_s=reading, score_s=computing)
    print("Support", stats, flush=True)
    return values, stats


def run(profile, scope):
    numba.set_num_threads(max(1, min(numba.get_num_threads(), grant() - 1)))
    reference = references()
    for role in ("receiver", "fit"):
        menu = getattr(rel_issue, "load_" + role)()
        values, stats = evaluate(menu, *reference, profile)
        if not profile:
            publish(ROOT / role, header(role), menu, values, stats, scope)
        del menu, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.mode == "profile", scope)
    print(usage.process(), scope.report())
