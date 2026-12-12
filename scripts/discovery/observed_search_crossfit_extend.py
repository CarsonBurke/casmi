"""Only the still-unseen 68,854 FIT owners, streamed in peak × route blocks."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes, panel_spectra
from scripts.discovery import observed_bank_codec as codec
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_crossfit_fused as fused
from scripts.discovery import observed_search_crossfit_mask as bitset
from scripts.discovery import observed_search_crossfit_project as schema
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_features as features
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

SOURCE = "7f3b560e89ac0dec0ffefb43ff08f0e86debe9fc16c50c157d6686a084e1092c"
PREVIOUS = "f78996edc8fadbb33fa695cb6f938e6854c3740e5f1905dac35e501d8a4507b8"
PROFILE = "6598ee6f5aba444b6ff6afb5b2f8200985ce9d8ede0644d57a637561408fd72e"


def binding():
    proof = control.cf.ROOT / "speed-0a46cc3e.json"
    report = json.loads(proof.read_bytes())
    require(
        data.digest(proof) == PROFILE
        and report["implementation"] == data.digest(fused.__file__)
        and report["worst"] == 0.0,
        "unverified event algorithm",
    )
    return dict(
        schema="casmi.discovery.products.complete.v1",
        issuer=data.digest(__file__),
        profile=PROFILE,
        format=schema.binding(),
        kernel={m.__name__: data.digest(m.__file__) for m in (bitset, fused, codec)},
    )


def take(batch, left, right):
    """Slice only complete groups, with relative offsets and zero-copy scan arrays."""
    q = batch.owner_offsets[left : right + 1]
    a, b = int(q[0]), int(q[-1])
    p = batch.peak_off[a : b + 1]
    peaks = slice(p[0], p[-1])
    return panel_spectra.TrainingBatch(
        **{name: getattr(batch, name)[a:b] for name in (*panel_spectra.COLUMNS, "ce")},
        peak_off=p - p[0],
        owner_offsets=q - q[0],
        mz=batch.mz[peaks],
        intensity=batch.intensity[peaks],
        _vocab=batch._vocab,
    )


def plan(grid):
    table = fit_routes.load(SOURCE, grid)
    require(np.array_equal(table.rows, np.arange(fit_routes.N)), "wrong role")
    covered, prior = control.previous(table, PREVIOUS, grid)
    public = control.columns()
    declared, _, fresh = control.known(table, covered, public)
    rows = table.rows[~covered]
    counts = np.bincount(table.routes.owner[fresh], minlength=len(table.rows))
    require(
        not np.any(counts[covered]) and len(fresh) + len(declared) + len(prior) == len(table.routes.owner),
        "uncovered cells",
    )
    doc = dict(
        input=SOURCE,
        previous=PREVIOUS,
        axes=control.coordinates(table),
        covered=np.flatnonzero(covered).tolist(),
        prior=len(prior),
        declared=len(declared),
        included=data.sha(fresh.astype(np.int32)),
        total=len(table.routes.owner),
    )
    return doc, rows, counts[rows], table.routes.group[fresh], public.context[rows]


def project(rows, counts, groups, context, result, grid):
    start = perf_counter()
    cuts = np.r_[0, counts.cumsum()]
    totals = np.zeros(9)
    owners = fit_routes.owners()[rows]

    def task(a, b, batch):
        t = perf_counter()
        sl = slice(cuts[a], cuts[b])
        axis = np.repeat(np.arange(b - a), counts[a:b])
        values, counters = fused.project(batch, grid, axis, groups[sl])
        result[sl] = values
        work = np.diff(batch.peak_off[batch.owner_offsets]) @ counts[a:b]
        return np.array([b - a, len(batch), len(batch.mz), len(values), work, *counters, perf_counter() - t])

    pending = deque()
    workers = grant()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (sl, batch) in enumerate(fit_routes.blocks(rows)):
            require(
                np.array_equal(batch.owners, owners[sl])
                and np.array_equal(features.context(batch), context[sl]),
                "wrong context or row",
            )
            for left, right in features.split_batches(batch, counts[sl], work=7_000_000):
                sub = take(batch, left, right)
                pending.append(pool.submit(task, sl.start + left, sl.start + right, sub))
                if len(pending) >= 5 * workers:
                    totals += pending.popleft().result()
            if i % 20 == 19:
                print(
                    i + 1,
                    int(totals[0]),
                    int(totals[3]),
                    int(totals[4]),
                    round(perf_counter() - start, 3),
                    flush=True,
                )
        while pending:
            totals += pending.popleft().result()
    keys = ("n", "scans", "peaks", "edges", "peak_root", "states", "peak_calls", "events", "parallel_seconds")
    stats = dict(zip(keys, totals.tolist(), strict=True))
    require(
        stats["n"] == len(rows)
        and stats["edges"] == len(groups)
        and stats["peaks"] == int(context[:, 2].sum(dtype=np.float64)),
        "missing evidence",
    )
    stats["elapsed"] = perf_counter() - start
    return stats


def issue(scope):
    proof = binding()
    grid = obs.catalogue()
    doc, rows, counts, groups, context = plan(grid)
    print(len(rows), len(groups), usage.process(), flush=True)
    with TemporaryDirectory(dir=schema.ROOT) as tmp:
        stage = Path(tmp) / "matrix"
        stage.mkdir()
        path = stage / "physical.npy"
        result = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=(len(groups), fused.base.WIDTH)
        )
        stats = project(rows, counts, groups, context, result, grid)
        result.flush()
        del result
        require(binding() == proof, "changed code")
        doc.update(
            binding=proof,
            sha256=data.digest(path),
            bytes=path.stat().st_size,
            stats=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        header = stage / "receipt.json"
        header.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(header)
        stage.rename(schema.ROOT / pin)
        print(pin, stats, doc["usage"], doc["scope"], flush=True)


def load(pin):
    require(len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), "invalid projection pin")
    root = schema.ROOT / pin
    header = root / "receipt.json"
    require(
        root.resolve() == root.absolute() and not header.is_symlink() and data.digest(header) == pin,
        "wrong complete response",
    )
    doc = json.loads(header.read_bytes())
    require(
        doc["binding"] == binding() and doc["input"] == SOURCE and doc["previous"] == PREVIOUS,
        "changed measured releases",
    )
    path = root / "physical.npy"
    require(not path.is_symlink() and data.digest(path) == doc["sha256"], "changed response")
    result = np.load(path, allow_pickle=False, mmap_mode="c")
    require(
        result.shape == (doc["stats"]["edges"], fused.base.WIDTH) and result.dtype == np.float32,
        "changed axes",
    )
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
