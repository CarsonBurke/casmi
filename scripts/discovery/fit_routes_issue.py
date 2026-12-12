"""Issue the measured-role training projection. Only verified FIT scan/owner pairs are eligible."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes as routes
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def profile(rows):
    """Collect precursor observations without retaining peaks or answer-dependent columns."""
    counts, pmz, carrier = [], [], []
    vocabulary = None
    for span, batch in routes.blocks(rows):
        require(
            len(batch.owners) == span.stop - span.start
            and (vocabulary is None or batch._vocab == vocabulary),
            "mixed adduct convention",
        )
        counts.append(np.diff(batch.owner_offsets))
        pmz.append(batch.precursor_mz)
        carrier.append(batch.adduct_id)
        vocabulary = batch._vocab
    return SimpleNamespace(
        owner_offsets=np.r_[np.int64(0), np.concatenate(counts).cumsum()],
        precursor_mz=np.concatenate(pmz),
        adduct_id=np.concatenate(carrier),
        _vocab=vocabulary,
    )


def take(x, a, b):
    start, end = x.owner_offsets[[a, b]]
    return SimpleNamespace(
        owner_offsets=x.owner_offsets[a : b + 1] - start,
        precursor_mz=x.precursor_mz[start:end],
        adduct_id=x.adduct_id[start:end],
        _vocab=x._vocab,
    )


def publish(size, scope):
    start = perf_counter()
    rows = routes.select(size)
    grid = routes.observed_search.catalogue()
    banned = routes.search.exclusions([])
    parent = routes.binding()
    x = profile(rows)
    print("inputs", len(rows), len(x.precursor_mz), perf_counter() - start, flush=True)
    routes.ROOT.mkdir(exist_ok=True, parents=True)
    coverage = np.zeros(len(grid.reps), np.int64)
    rows_count = []
    declared = []
    edges = 0
    with TemporaryDirectory(dir=routes.ROOT) as tmp:
        dest = Path(tmp) / "routes"
        dest.mkdir()
        with ExitStack() as files:
            outputs = {k: files.enter_context((dest / k).open("xb")) for k in routes.FIELDS}
            digests = {k: hashlib.sha256() for k in outputs}
            for a in range(0, size, 128):
                b = min(a + 128, size)
                panel = routes.search.enumerate_routes(take(x, a, b), grid, banned)
                counts = np.diff(panel.offsets).astype(np.int32)
                for k, dtype in routes.FIELDS.items():
                    values = np.asarray(counts if k == "counts" else getattr(panel, k), dtype=dtype)
                    outputs[k].write(values)
                    digests[k].update(values)
                np.add.at(coverage, panel.group, 1)
                rows_count.append(np.bincount(panel.owner, weights=panel.visible, minlength=b - a))
                declared.append(
                    np.bincount(panel.owner, weights=panel.visible * panel.declared, minlength=b - a)
                )
                edges += len(panel.owner)
                if a % 4096 == 0:
                    print("first", a, edges, perf_counter() - start, flush=True)
        total = np.concatenate(rows_count)
        first = np.concatenate(declared)
        stats = dict(
            positions=int(total.sum()),
            declared=int(first.sum()),
            no_alternates=int((total == first).sum()),
            empty=int((total == 0).sum()),
            quantiles=np.quantile(total, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
            unique=int(grid.reps[coverage > 0].sum()),
            groups=int((coverage > 0).sum()),
            largest=int(coverage.max()),
            scan_count=len(x.precursor_mz),
        )
        require(parent == routes.binding(), "producer changed")
        doc = dict(
            size=size,
            binding=parent,
            edges=edges,
            ordinals=data.sha(rows),
            stats=stats,
            files={k: v.hexdigest() for k, v in digests.items()},
            scope=scope.report(),
            usage=usage.process(),
            seconds=perf_counter() - start,
        )
        check = dest / "receipt.json"
        check.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(check)
        dest.rename(routes.ROOT / pin)
        print("released", pin, edges, stats, doc["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int)
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(args.size, scope)
    print(usage.process(), scope.report())
