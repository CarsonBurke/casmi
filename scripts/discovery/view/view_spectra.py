"""Two signed, complementary TRAIN acquisition views in catalogue fit order."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.discovery import fit_projection as fit
from scripts.discovery import refit_spectra as sparse
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_view_spectra_20261211")
FIT = "e1f10c682dcf4cb064ee806b1ca8cd48b77358b4c9c74d5b7e5f2b6989c986fa"
ISSUER = Path(__file__).with_name("view_spectra_issue.py")
VIEWS = ("first", "second")


def _header():
    return dict(
        schema="casmi.discovery.fit-views.v1",
        role="fit",
        teacher=[0],
        projection=fit.RECEIPT_SHA,
        pairs=fit.PAIRS_SHA,
        owners=fit.OWNERS_SHA,
        issuer=digest(ISSUER),
        spectra=sparse._header(),
        allow_evaluation=False,
        allow_promotion=False,
    )


def _validate(views, rows):
    """An exact cover of the fit pairs, with one overlap per singleton."""
    owners, counts = np.unique(rows[:, 1], return_counts=True)
    require(len(views) == 2 and np.all(np.diff(rows[:, 0].astype(np.int64)) > 0), "invalid role order")
    observed = np.zeros(len(rows), np.int8)
    for x in views:
        require(
            np.array_equal(owners, x.owners)
            and x.owner_offsets.shape == (len(owners) + 1,)
            and x.owner_offsets[0] == 0
            and x.owner_offsets[-1] == len(x.scan),
            "changed view owner axis",
        )
        lengths = np.diff(x.owner_offsets)
        require(np.all(lengths > 0) and (np.abs(2 * lengths - counts) <= 1).all(), "unbalanced view")
        inc = x.scan[1:] > x.scan[:-1]
        inc[x.owner_offsets[1:-1] - 1] = True
        pos = np.searchsorted(rows[:, 0], x.scan)
        require(
            inc.all()
            and (pos < len(rows)).all()
            and np.array_equal(rows[pos, 0], x.scan)
            and np.array_equal(rows[pos, 1], np.repeat(owners, lengths)),
            "unauthorized or repeated scan",
        )
        observed[pos] += 1
        sparse._validate_csr(x.indptr, x.indices, x.values, len(owners))
    singleton = counts == 1
    require(
        np.array_equal(observed, 1 + singleton[np.searchsorted(owners, rows[:, 1])]),
        "incomplete scan partition",
    )
    a, b = views
    require(
        np.array_equal(np.diff(a.indptr)[singleton], np.diff(b.indptr)[singleton]), "changed singleton length"
    )
    for i in np.flatnonzero(singleton):
        lo, hi = a.indptr[i : i + 2]
        m, n = b.indptr[i : i + 2]
        require(
            np.array_equal(a.indices[lo:hi], b.indices[m:n])
            and np.array_equal(a.values[lo:hi], b.values[m:n]),
            "changed singleton observation",
        )


def _open(root, pin, rows):
    meta = json.loads(fit._read(root / "receipt.json", pin))
    files = meta.pop("files")
    names = {f"{v}_{k}" for v in VIEWS for k in sparse.TYPES}
    require(
        meta == _header()
        and files.keys() == names
        and {p.name for p in root.iterdir()} == names | {"receipt.json"},
        "changed view contract",
    )
    require(sha(rows) == meta["pairs"], "changed view role")

    def column(view, key):
        name = f"{view}_{key}"
        spec = files[name]
        return fit._read(root / name, spec["sha256"], spec["bytes"])

    result = tuple(sparse.Spectra(*(column(v, k) for k in sparse.TYPES), pin) for v in VIEWS)
    _validate(result, rows)
    return result


def load_fit() -> tuple[sparse.Spectra, sparse.Spectra]:
    """No receiver I/O. Each scan contributes to one view except singleton bags."""
    rows = fit.fit_rows()
    views = _open(ROOT, FIT, rows)
    require(sha(views[0].owners) == fit.OWNERS_SHA, "changed fit owner order")
    return views
