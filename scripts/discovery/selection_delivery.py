"""Publish the competition-only density using public flags under serving visibility."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage

ROOT = Path("data/tmp/discovery_selection_delivery_20261212")
PRODUCTION = ROOT / "production"
MANIFEST = Path("data/tmp/discovery_observed_physical_20261212/path/bundle/manifest.json")
POLICY = "afe4a4a11ac7071f52fa35215337495873e71b3fe87c4690d9a93a6a42e1276b"
ISOMERS = Path("data/e2s/isomers")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def isolate():
    """Restrict project data access to catalogue files, serving manifest and this new release."""
    data = Path("data").resolve()
    destination = ROOT.resolve()
    permitted = {
        (ISOMERS / name).resolve()
        for name in ("group_mass.npy", "group_formula.npy", "group_off.npy", "group_rep.npy", "flags.npy")
    } | {MANIFEST.resolve()}

    def check(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        raw = args[0]
        path = Path(raw.decode() if isinstance(raw, bytes) else raw)
        if "data" not in path.parts:
            return
        path = path.resolve()
        if path.is_relative_to(data) and path not in permitted and not path.is_relative_to(destination):
            raise ValueError("unexpected data dependency in production aggregation")

    sys.addaudithook(check)


def issue(scope):
    from casmi.inverse import observed_search, selection_density
    from casmi.retrieval import a1_context
    from scripts.discovery import observed_search as source
    from scripts.discovery import selection_admit_counts as tally

    flags = ISOMERS / "flags.npy"
    pin = a1_context._SHA256["flags.npy"]
    if PRODUCTION.exists() or digest(flags) != pin or digest(MANIFEST) != POLICY:
        raise ValueError("different or duplicate deployment")
    inventory = source.catalogue()
    excluded = observed_search.exclusions([])
    if len(excluded) != 4:
        raise ValueError("changed competition alias policy")
    source_flags = np.load(flags, mmap_mode="r", allow_pickle=False)
    start = perf_counter()
    table = tally.measure(inventory, source_flags, excluded)
    counted = perf_counter()
    # The entire first component is physical visibility. Validate it from the independent serving axis.
    expected = inventory.reps.astype(np.int64)
    groups = np.searchsorted(inventory.off, excluded, side="right") - 1
    if np.any(excluded - inventory.off[groups] >= inventory.reps[groups]):
        raise ValueError("inactive deployment alias")
    np.subtract.at(expected, groups, 1)
    if not np.array_equal(expected, table.counts[:, 0]):
        raise ValueError("incomplete deployment")
    density = table.dense()
    scale = float(expected @ np.exp(density)) / (3 * expected.sum())
    if not np.isfinite(density).all() or abs(scale - 1) > 1e-11:
        raise ValueError("population mass drift")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "production"
        stage.mkdir()
        path = stage / "density.npz"
        table.save(path)
        artifact = digest(path)
        packed = perf_counter()
        check = selection_density.load(path, artifact, inventory)
        if not np.array_equal(table.counts, check.counts) or not np.array_equal(density, check.dense()):
            raise ValueError("changed physical summary")
        proof = dict(
            schema="casmi.selection.production.v1",
            policy=POLICY,
            aliases=hashlib.sha256(excluded.astype("<i8")).hexdigest(),
            catalogue=source.PINS,
            flags=pin,
            axis=table.axis,
            table=artifact,
            bytes=path.stat().st_size,
            emitter=digest(__file__),
            counting=digest(tally.__file__),
            decoder=digest(selection_density.__file__),
            serving_only=True,
            allow_evaluation=False,
            allow_training=False,
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(proof, indent=2, sort_keys=True, allow_nan=False) + "\n")
        record = digest(receipt)
        stage.rename(PRODUCTION)
    print(
        dict(
            receipt=record,
            table=artifact,
            bytes=proof["bytes"],
            normalization=abs(scale - 1),
            count_s=counted - start,
            pack_s=packed - counted,
            read_s=perf_counter() - packed,
            usage=usage.process(),
            scope=scope.report(),
        )
    )


if __name__ == "__main__":
    isolate()
    with usage.Scope() as scope:
        issue(scope)
