"""Read signed raw FIT K2 evidence and its exact virtual K1 input.

The caller supplies a K2 pin. This fixes the K1, menu and spectral pins
recursively. No source discovery by newest filename or implicit default.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import fit_routes_bridge as first
from scripts.discovery import (
    fit_routes_two_graph,
    fit_routes_two_match,
    ion_two_cut_issue,
    path_archive,
    rel_issue,
)
from scripts.discovery import observed_two_channel as second
from scripts.discovery import observed_two_channel_issue as events
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fit_routes_two_20261212/issue")
ISSUER = Path(__file__).with_name("fit_routes_two_issue.py")


def binding(bridge, menu):
    require(
        all(
            isinstance(key, str) and len(key) == 64 and len(bytes.fromhex(key)) == 32
            for key in (bridge, menu)
        ),
        "missing K1 or menu receipt",
    )
    sources = (
        first,
        fit_routes_two_graph,
        fit_routes_two_match,
        fit_routes_two_match.first,
        path_archive,
        second,
        second.modal,
        second.raw,
        second.match,
        events,
        ion_two_cut_issue,
    )
    return dict(
        schema="casmi.discovery.fit.routes.two.v1",
        role="fit",
        policy="products",
        menu=menu,
        bridge=bridge,
        prior=path_archive.path_reader_fit.binding("fit"),
        issuer=data.digest(ISSUER),
        loader=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        channels=[data.sha(x) for x in second.modal.channels()],
        allow_promotion=False,
        allow_evaluation=False,
    )


def layout(n, positions, rows, marks):
    require(
        1 < n <= first.N * first.K + 1
        and first.N * first.K <= positions <= first.N * first.K**2
        and positions % first.K == 0
        and 0 < rows < 2**31
        and 0 < marks < 2**31,
        "invalid FIT K2 extent",
    )
    return dict(**ion_two_cut_issue.layout(n, positions, rows, marks), isotope=("u1", (marks,)))


def manifest(pin):
    require(ROOT.absolute() == ROOT.resolve() and len(pin) == 64, "missing or aliased FIT K2 root")
    receipt = ROOT / "receipt.json"
    path_archive._identity(receipt.lstat())
    doc = json.loads(rel_issue._read(receipt, pin, 65536))
    source = doc["binding"]
    require(source == binding(source["bridge"], source["menu"]), "changed FIT K2 producer")
    spec = layout(**doc["size"])
    cols = path_archive._columns("paths", ROOT, spec, doc["files"])
    return doc, sorted(cols, key=lambda c: -c.size)


def _read(columns, stage, workers):
    pending = {}
    arrays = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = [(c, pool.submit(c.read, stage)) for c in columns]
        for c, future in work:
            array, scratch, identity = future.result()
            require(
                c.path.absolute() == c.path.resolve() and identity == path_archive._identity(c.path.lstat()),
                "replaced FIT K2 column",
            )
            arrays[c.path.name] = array
            if scratch is not None:
                pending[c.key] = scratch
    return arrays, pending


def _assemble(pin, doc, virtual, arrays):
    require(
        virtual.role == "fit"
        and virtual.policy == "products"
        and virtual.menu == doc["binding"]["menu"]
        and virtual.sha256 == doc["binding"]["bridge"]
        and virtual.source.index.shape == (first.N, first.K)
        and virtual.index.size == doc["size"]["positions"]
        and len(virtual.sid) == doc["size"]["n"]
        and data.sha(virtual.sid) == doc["sid"]
        and data.sha(virtual.index) == doc["index"],
        "different virtual K2 projection",
    )
    inv = second.k2.Inventory(*(arrays.pop(k) for k in events.GEOMETRY))
    require(
        (np.diff(inv.ring_off).astype(np.uint32) <= 256).all()
        and (inv.exposure >= 0).all()
        and np.array_equal(inv.exposure[:, 0], _central(virtual.cut_off)),
        "invalid K2 geometry counts",
    )
    paths = second._wrap(virtual, inv, **arrays, pin=pin)
    path_archive._verify_csr(virtual, paths)
    return paths


def _central(cut_off):
    k = np.diff(cut_off)
    return k * (k - 1) // 2


def archive(pin, *, stage=None, stats=None):
    """Parallel authentication and optional staging. Only verified data escapes."""
    started = perf_counter()
    doc, columns = manifest(pin)
    workers = min(grant(), 6)
    source = doc["binding"]
    staged, menu_out, timings = {}, {}, {}

    def bridge(n):
        return first.load(
            source["bridge"], stage=stage, staged=staged, stats=timings, workers=n, menu_out=menu_out
        )

    if workers < 2:
        virtual = bridge(1)
        arrays, pending = _read(columns, stage, 1)
    else:
        reserved = min(workers // 2, 3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_read, columns, stage, reserved)
            virtual = bridge(workers - reserved)
            arrays, pending = future.result()
    staged.update(pending)
    paths = _assemble(pin, doc, virtual, arrays)
    menu = menu_out["menu"]
    require(
        menu.sha256 == menu.offsets.menu == menu.offsets.sha256 == source["menu"]
        and np.array_equal(np.isfinite(menu.offsets.transfer), menu.valid)
        and np.array_equal(np.isfinite(menu.offsets.joint), menu.valid),
        "wrong FIT energy or candidate mask",
    )
    proof = dict(
        role="fit",
        menu=menu.sha256,
        bridges=source["bridge"],
        paths=pin,
        offsets=menu.offsets.sha256,
        k2_isotope=doc["files"]["isotope"],
    )
    if stats is not None:
        stats.update(
            k1=timings,
            workers=workers,
            k2_bytes=sum(c.size for c in columns),
            verified_s=perf_counter() - started,
        )
    return path_archive.Archive(
        virtual,
        paths,
        SimpleNamespace(unique=virtual.sites),
        menu.offsets,
        proof,
        staged,
    )


def _external(bridge, doc):
    """Do not accept a crossed supplied object with a copied release name."""
    k1, spec = first._manifest(doc["binding"]["bridge"])
    fields = dict(physical=bridge.source.index, unique=bridge.sites)
    for name in (
        "sid",
        "owner",
        "position",
        "index",
        "channel",
        "heavy",
        "whole",
        "cut_off",
        "cuts",
        "mask",
        "hit_off",
        "hits",
        "isotope",
    ):
        fields[name] = getattr(bridge, name)
    for name, x in fields.items():
        _, dtype, shape = spec[name]
        require(
            x.shape == shape and x.dtype == dtype and data.sha(x) == k1["files"][name],
            "changed supplied K1 field " + name,
        )
    require(
        bridge.values.shape == (len(bridge.owner), 96, 16)
        and bridge.values.dtype == np.float32
        and data.sha(bridge.values) == k1["values"],
        "changed supplied K1 spectrum",
    )


def load(pin, bridge=None):
    """Return observed_two_channel.Inputs aligned with bridge or its signed source."""
    if bridge is None:
        return archive(pin).paths
    doc, columns = manifest(pin)
    _external(bridge, doc)
    arrays, _ = _read(columns, None, min(4, grant()))
    return _assemble(pin, doc, bridge, arrays)
