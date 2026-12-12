"""Unlabelled, measured formula and carrier alternatives on the immutable FIT role."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.inverse import observed_search as search
from scripts.discovery import (
    fit_projection,
    observed_search,
    observed_search_training,
    panel_spectra,
    scan_rows,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fit_routes_20261212")
N = 70902
FIELDS = dict(
    counts="<i4", group="<i4", evidence="<f8", probability="<f8", distance="<f8", narrow="?", channels="<u2"
)
PUBLISHER = Path(__file__).with_name("fit_routes_issue.py")


def binding():
    return dict(
        schema="casmi.discovery.fit.routes.v1",
        release=fit_projection.RECEIPT_SHA,
        owners=fit_projection.OWNERS_SHA,
        exposure=fit_projection.PAIRS_SHA,
        scans=panel_spectra.RECEIPT_SHA,
        groups=observed_search.PINS,
        blacklist=search.exclusions([]).tolist(),
        producer=data.digest(PUBLISHER),
        adapter=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (
                search,
                observed_search,
                observed_search_training,
                fit_projection,
                scan_rows,
                panel_spectra,
            )
        },
        columns=FIELDS,
        role="fit",
        allow_promotion=False,
    )


def select(n):
    """A nested, fixed subset, independent of metadata, fold and answers."""
    require(0 < n <= N, "bad FIT extent")
    hashed = np.arange(N, dtype=np.uint32) * np.uint32(2654435761)
    return np.sort(hashed.argsort()[:n]).astype(np.int32)


def owners():
    values = np.frombuffer(
        fit_projection._read(fit_projection.ROOT / "owners", fit_projection.OWNERS_SHA, 4 * N), "<u4"
    )
    require((values[1:] > values[:-1]).all(), "changed owner axis")
    return values


def blocks(rows):
    """Yield selected, complete training acquisitions, by owner, without loading molecule labels."""
    require(
        rows.dtype == np.int32
        and rows.ndim == 1
        and len(rows)
        and rows[0] >= 0
        and rows[-1] < N
        and (rows[1:] > rows[:-1]).all(),
        "unsorted FIT ordinals",
    )
    requested = owners()[rows]
    full = scan_rows.physical(fit_projection.fit_rows())
    pairs = full[np.isin(full[:, 1], requested)]
    q = s = 0
    for source in panel_spectra.TrainingSpectra():
        stop = np.searchsorted(requested, source.owners[-1], side="right")
        if stop == q:
            continue
        keep = np.searchsorted(source.owners, requested[q:stop])
        require((keep < len(source.owners)).all(), "missing FIT owner")
        batch = observed_search_training.take(source, keep)
        end = s + len(batch)
        require(
            np.array_equal(batch.owners, requested[q:stop])
            and np.array_equal(batch.scan, pairs[s:end, 0])
            and np.array_equal(batch.mol_id, pairs[s:end, 1]),
            "changed physical acquisition",
        )
        yield slice(q, stop), batch
        q, s = stop, end
    require(q == len(rows) and s == len(pairs), "truncated FIT projection")


@dataclass(frozen=True, slots=True)
class Data:
    rows: np.ndarray
    owners: np.ndarray
    routes: search.Routes
    banned: np.ndarray
    sha256: str

    @property
    def ids(self):
        return self.owners


def restore(columns, grid, banned):
    counts = columns["counts"]
    groups = columns["group"]
    require(
        (counts >= 0).all()
        and counts.sum() == len(groups)
        and (groups >= 0).all()
        and (groups < len(grid.mass)).all(),
        "wrong physical groups",
    )
    start = grid.off[groups].astype(np.int64, copy=False)
    size = grid.reps[groups].astype(np.int32)
    visible = size - (np.searchsorted(banned, start + size) - np.searchsorted(banned, start)).astype(np.int32)
    owner = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    routes = search.Routes(
        owner,
        groups,
        start,
        size,
        visible,
        columns["evidence"],
        columns["probability"],
        (columns["channels"] & 1) != 0,
        columns["narrow"],
        columns["distance"],
        columns["channels"],
        np.bincount(owner, weights=visible, minlength=len(counts)) == 0,
    )
    routes.check(len(counts))
    return routes


def load(pin, grid=None):
    require(len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), "invalid route receipt")
    root = ROOT / pin
    path = root / "receipt.json"
    require(
        root.resolve() == root.absolute()
        and {p.name for p in root.iterdir()} == {"receipt.json", *FIELDS}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir())
        and data.digest(path) == pin,
        "invalid route payload",
    )
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding(), "changed route producer")
    rows = select(doc["size"])
    require(data.sha(rows) == doc["ordinals"], "changed route cohort")

    def column(key, dtype):
        file = root / key
        n = len(rows) if key == "counts" else doc["edges"]
        require(
            file.stat().st_size == n * np.dtype(dtype).itemsize and data.digest(file) == doc["files"][key],
            "changed physical column " + key,
        )
        return np.memmap(file, dtype=dtype, mode="r")

    columns = {k: column(k, t) for k, t in FIELDS.items()}
    banned = search.exclusions([])
    routes = restore(columns, observed_search.catalogue() if grid is None else grid, banned)
    return Data(rows, owners()[rows], routes, banned, pin)
