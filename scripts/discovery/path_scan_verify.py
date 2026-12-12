"""Rebuild virtual observations from K1 column 6 and verify all scan-context axes on CPU."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    fit_routes_bridge,
    fit_routes_two,
    observed_bridge_issue,
    observed_bridge_release,
    path_archive,
    rel_ions,
)
from scripts.discovery import (
    path_scan_table as scan,
)
from scripts.discovery import (
    path_scan_virtual as virtual,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PATHS = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"


def _read(first, spec, key):
    section, dtype, shape = spec[key]
    return path_archive.Column(
        section, fit_routes_bridge.ISSUE / key, first["files"][key], dtype, shape
    ).read()[0]


def _properties(values, role):
    duplicate = excess = count = 0
    for a in range(0, len(values), 2048):
        v = values[a : a + 2048]
        m = v[:, :, 0].astype(np.float64)
        live = m > 0
        count += live.sum()
        excess += (m > v[:, :, 2] + 2.0).sum()
        keys = (m.view(np.int64) & ((1 << 53) - 1)) ^ (v[:, :, 5].astype(np.int64) << 53)
        order = np.argsort(keys, axis=1)
        u = np.take_along_axis(m, order, axis=1)
        s = np.take_along_axis(v[:, :, 5], order, axis=1)
        duplicate += ((u[:, 1:] == u[:, :-1]) & (u[:, 1:] > 0) & (s[:, 1:] == s[:, :-1])).sum()
    print(role, "retained", count, "above_pmz+2", excess, "retained_dup", duplicate, flush=True)


def _fit():
    second = fit_routes_two.manifest(PATHS)[0]["binding"]
    bridge = second["bridge"]
    first, spec = fit_routes_bridge._manifest(bridge)
    owner = _read(first, spec, "owner")
    code = _read(first, spec, "code")
    meta, cols = scan.columns("fit")
    n = meta["owners"]
    scans, peaks, retained = (cols[k].read()[0] for k in ("scans", "peaks", "retained"))
    require(
        scans[0] == peaks[0] == 0
        and scans[-1] == len(peaks) - 1
        and peaks[-1] == meta["peaks"]
        and np.all(np.diff(scans) > 0)
        and np.all(np.diff(peaks) > 0),
        "inconsistent acquisition maps",
    )
    b = peaks[scans]
    require(np.all((retained == -1) | ((retained >= b[:-1, None]) & (retained < b[1:, None]))), "bad address")
    ions = rel_ions.load_fit()
    require(
        data.sha(ions.values) == meta["values"]
        and data.sha(ions.owners) == meta["roster"]
        and np.array_equal(ions.valid, retained >= 0),
        "different FIT observations",
    )
    _properties(ions.values, "fit")
    v = np.zeros((len(owner) + 1, 96, 16), np.float32)
    changed = 0
    for start in range(0, len(owner), 2048):
        p = slice(start, min(start + 2048, len(owner)))
        v[p] = ions.values[owner[p]]
        changed += np.count_nonzero((v[p, :, 6] != code[p]).any(axis=1))
        v[p, :, 6] = code[p]
    del ions
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]]).astype(np.int32)
    lengths = np.diff(np.r_[starts, np.int32(len(owner))])
    table = SimpleNamespace(
        peaks=torch.from_numpy(v),
        router=SimpleNamespace(
            start=torch.from_numpy(starts), length=torch.from_numpy(lengths), pad=len(owner)
        ),
        proof=dict(role="fit", paths=PATHS, bridges=bridge, menu=second["menu"], n=n, virtual=len(owner)),
    )
    stats = {}
    virtual.attach(table, stats=stats)
    lookup = table.scan_context
    assert lookup.shape == (len(v), 96, 48)
    for i in range(0, len(v), 1024):
        ids = torch.arange(i, min(len(v), i + 1024), dtype=torch.int32)
        ref = np.r_[owner, np.int32(n)][ids.numpy()]
        require(torch.equal(lookup[ids], lookup.values[ref]), "alias mismatch")
    require(not lookup.values[-1].any(), "nonzero terminal")
    print("fit", stats, len(owner), "carrier_changed", changed, usage.process(), flush=True)


def _check_roles():
    for role in ("receiver", "historical"):
        doc, _ = scan.columns(role)
        p = dict(role=role, ions=doc["binding"]["ions"], menu=doc["binding"]["historical"])
        t = SimpleNamespace(peaks=torch.empty(doc["owners"], 96, 16), proof=p)
        scan.attach(t, role)
        print(role, t.scan_context.shape, usage.process(), flush=True)
    for role in ("history", "prospective"):
        folder = observed_bridge_issue.ROOT / role
        receipt = folder / "receipt.json"
        require(data.digest(receipt) == observed_bridge_release.PINS[role], "changed raw release")
        files = json.loads(receipt.read_text())["files"]

        def column(k, folder=folder, files=files):
            path = folder / (k + ".npy")
            require(data.digest(path) == files[k], "bad observed column")
            return np.load(path, allow_pickle=False)

        src = SimpleNamespace(owners=column("owners"), values=column("values"))
        _properties(src.values, role)
        ids = np.r_[np.arange(len(src.values), dtype=np.int32), np.int32(0)]
        v = SimpleNamespace(role=role, policy="products", owner=ids, source=src, values=src.values[ids])
        t = SimpleNamespace(peaks=torch.from_numpy(v.values))
        scan.attach(t, role, v, policy="products")
        require(torch.equal(t.scan_context[0], t.scan_context[-1]), "duplicate mismatch")
        print(role, t.scan_context.shape, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        _check_roles()
        _fit()
    print(scope.report())
