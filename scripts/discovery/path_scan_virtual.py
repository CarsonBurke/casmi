"""Address full-scan evidence from padded, carrier-expanded raw FIT rows.

After fit_routes_table.Table initialization, call attach(table). The ordinary
expression table.scan_context[rows.ids] performs two device-only gathers.
Only one 96-by-48 payload per physical owner is stored. One zero record and
one terminal address protect padding. The optional stats receives mount time.
"""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
import torch

from scripts.discovery import (
    fit_routes_bridge,
    fit_routes_table,
    fit_routes_two,
    path_archive,
    path_device,
)
from scripts.discovery import (
    path_scan_table as scan,
)
from scripts.discovery.refit_model_data import require

PIN = scan.release.FIT
DEPENDENCIES = (
    scan,
    scan.issue,
    scan.release,
    scan.scan_context,
    path_archive,
    path_device,
    fit_routes_table,
    fit_routes_two,
    fit_routes_bridge,
)


class Lookup:
    def __init__(self, values, index):
        self.values = values
        self.index = index
        self.device = values.device
        self.dtype = values.dtype
        self.shape = torch.Size((len(index), *values.shape[1:]))

    def __getitem__(self, ids):
        require(
            ids.device == self.device and ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64),
            "expected routed row ids",
        )
        return self.values.index_select(0, self.index.index_select(0, ids))


def _check(table, owner, n, pin):
    """Verify the actual resident observations, independent of copied table proof."""
    router = table.router
    peaks = table.peaks
    require(
        owner.dtype == np.int32
        and owner.ndim == 1
        and len(owner) >= n > 0
        and owner[0] == 0
        and owner[-1] == n - 1
        and np.all(np.diff(owner).astype(np.uint32) <= 1)
        and router.pad == len(owner)
        and router.start.dtype == router.length.dtype == torch.int32
        and peaks.shape == (len(owner) + 1, 96, 16)
        and peaks.dtype == torch.float32,
        "unexpected physical-to-virtual geometry",
    )
    starts = np.flatnonzero(np.r_[True, owner[:-1] != owner[1:]])
    lengths = np.diff(np.r_[starts, len(owner)])
    require(
        np.array_equal(router.start.cpu().numpy(), starts)
        and np.array_equal(router.length.cpu().numpy(), lengths)
        and not peaks[-1].any().item(),
        "changed virtual owner or terminal padding",
    )
    # fit_routes_bridge.load builds values = rel_ions.values[owner], then
    # replaces only column 6 with the signed code. Its digest binds all 16
    # columns jointly. Check all resident bytes in bounded chunks once.
    h = hashlib.sha256()
    cells = peaks[:-1]
    for start in range(0, len(cells), 2048):
        h.update(cells[start : start + 2048].detach().contiguous().cpu().numpy())
    require(h.hexdigest() == pin, "virtual peak content changed")


def _lookup(column, owner, device):
    n, h, w = column.shape
    row = column.size // n
    _, stage, _ = column.read(lambda x: path_device._Bytes(x.size + row, device))
    require(stage.cursor == column.size, "short physical scan payload")
    x = stage.data.view(torch.bfloat16).view(n + 1, h, w)
    x[-1].zero_()
    mapping = torch.from_numpy(np.r_[owner, np.int32(n)]).to(device)
    return Lookup(x, mapping)


def attach(table, *, stats=None):
    """Add one authenticated lookup. All existing fields, including proof, are retained."""
    started = perf_counter()
    proof = table.proof
    require(proof["role"] == "fit" and not hasattr(table, "scan_context"), "unexpected raw FIT table")
    second = fit_routes_two.manifest(proof["paths"])[0]["binding"]
    first, spec = fit_routes_bridge._manifest(proof["bridges"])
    doc, fields = scan.columns("fit")
    n = doc["owners"]
    require(
        second["bridge"] == proof["bridges"]
        and first["binding"]["menu"] == second["menu"] == proof["menu"]
        and first["binding"]["ions"] == second["prior"]["ions"] == doc["binding"]["ions"]
        and proof["n"] == n == fit_routes_bridge.N
        and proof["virtual"] == first["size"]["v"],
        "crossed FIT acquisition projection",
    )
    section, dtype, shape = spec["owner"]
    file = fit_routes_bridge.ISSUE / "owner"
    owner = path_archive.Column(section, file, first["files"]["owner"], dtype, shape).read()[0]
    _check(table, owner, n, first["values"])
    checked = perf_counter()
    table.scan_context = _lookup(fields["features"], owner, table.peaks.device)
    if stats is not None:
        stats.update(scan_check_s=checked - started, scan_load_s=perf_counter() - checked)
    return table
