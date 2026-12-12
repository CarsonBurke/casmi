"""Issue acquisition-conditioned recurrent branches from immutable exposed inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes_menu, observed_ion_pages_release, path_archive, path_scan_release
from scripts.discovery import recurrence_routes as rr
from scripts.discovery import recurrence_routes_context as context
from scripts.discovery import recurrence_routes_inputs as inputs
from scripts.discovery import recurrence_routes_match as match
from scripts.discovery import refit_model_data as metadata
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_recurrence_routes_20261212")
ROLES = ("fit", "history", "prospective")
RAW = rr.audit
K = 128


def binding(role):
    from scripts.discovery import observed_tail_components

    require(role in ROLES, "invalid evidence role")
    modules = (
        rr,
        context,
        inputs,
        match,
        rr.windows,
        RAW,
        RAW.prior,
        observed_tail_components,
        match.one,
        match.two,
        match.pages,
        match.pages.modal,
        inputs.fit_routes,
        inputs.fit_routes_bridge,
        inputs.fit_routes_two,
        inputs.observed_ion_tail,
        RAW.calibration,
    )
    return dict(
        schema="casmi.discovery.recurrence.routes.v1",
        role=role,
        policy="products",
        calibrations=RAW.CALIBRATION,
        incidence=inputs.PATHS if role == "fit" else observed_ion_pages_release.PIN,
        measured=path_scan_release.FIT if role == "fit" else RAW.pages.release.PIN,
        producer=metadata.digest(__file__),
        sources={m.__name__: metadata.digest(m.__file__) for m in modules},
        trajectory=list(context.CONTEXT),
        scan=list(context.SCAN),
        mark=list(context.MARK),
        shift=rr.windows.SHIFT,
        allow_evaluation=False,
    )


def layout(q, v, c, m, s, e):
    require(
        0 < q <= 70902
        and q <= v < 2**24
        and 0 < c <= m // 2
        and 0 < s < 2**31
        and 0 < e < 2**31
        and m < 2**31,
        "invalid evidence extent",
    )
    return dict(
        owner=("<i4", (v,)),
        off=("<i4", (v * K + 1,)),
        events=("u1", (e, context.WIDTH)),
        axis=("<i4", (q + 1,)),
        context=("<f2", (c, len(context.CONTEXT))),
        support=("u1", (c, 3)),
        starts=("<i4", (c + 1,)),
        member_scan=("<i4", (m,)),
        occurrence=("<i4", (m,)),
        mark=("<f4", (m, 2)),
        scans=("<i4", (q + 1,)),
        scan=("<f4", (s, len(context.SCAN))),
    )


def _groups(source):
    root = fit_routes_menu.ROOT
    receipt = root / "receipt.json"
    pin = source.receipt["binding"]["menu"]
    raw = receipt.read_bytes()
    require(root.resolve() == root.absolute() and hashlib.sha256(raw).hexdigest() == pin, "wrong menu")
    doc = json.loads(raw)
    col = path_archive.Column(
        "formula", root / "groups", doc["files"]["groups"], "<i4", source.rows.physical.shape
    )
    groups = col.read()[0]
    require(np.array_equal(groups >= 0, source.rows.physical > 0), "changed formula assignments")
    return groups


def _origin(v, groups, owners, paths, bridge, menu):
    return dict(
        paths=paths,
        bridge=bridge,
        menu=menu,
        groups=metadata.sha(groups),
        physical=metadata.sha(owners),
        virtual=metadata.sha(v.owner),
        position=metadata.sha(v.position),
        index=metadata.sha(v.index),
    )


def _pack(batch, v, data, source, carriers, diag, groups, off, events):
    require(len(off) == v.index.size + 1 and off[-1] == len(events), "changed physical event coordinates")
    fields = context.contexts(batch, carriers, diag, data, source)
    records, support = context.annotate(source, data, groups, v.position, off, events)
    require(len(records) == len(events) and np.all(records[:, 10] > 0), "missing routed event")
    fields.update(owner=v.owner, off=off, events=records, support=support)
    return fields, len(batch.mz), data.excluded


def _piece(archive, groups, diag, sl, batch, table):
    selected = np.arange(sl.start, sl.stop, dtype=np.int32)
    v, x, take = inputs.local(archive, selected, batch)
    require(np.all(np.diff(take) == 1), "noncontiguous physical batch")
    carriers = RAW.prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    data = rr.components(x, batch, carriers)
    source = match.profiles(v, batch, x, carriers)
    rows = np.arange(len(v.owner), dtype=np.int32)
    off, events = match.project(rows, v.index, source, data, archive.geometry, table)
    relevant = diag[archive.scans[sl.start] : archive.scans[sl.stop]]
    return _pack(batch, v, data, source, carriers, relevant, groups[sl], off, events)


def _jobs(function, items):
    """Ordered stream with at most one future of slack beyond active jobs."""
    workers = min(4, grant())
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for args in items:
            pending.append(pool.submit(function, *args))
            if len(pending) > workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _training(writer, diag, info):
    archive = inputs.fit()
    v = archive.rows
    groups = _groups(archive)
    n = len(groups)
    authority = archive.receipt["binding"]
    require(
        info["axes"]["scans"] == metadata.sha(np.diff(archive.scans)) and len(diag) == archive.scans[-1],
        "different physical drift assignment",
    )
    origin = _origin(v, groups, archive.ions.owners, inputs.PATHS, authority["bridge"], authority["menu"])
    table = match.chemistry()
    print("opened", n, len(v.owner), usage.process(), flush=True)
    tasks = (
        (archive, groups, diag, sl, batch, table)
        for sl, batch in inputs.fit_routes.blocks(np.arange(n, dtype=np.int32))
    )
    for fields, peaks, excluded in _jobs(_piece, tasks):
        writer.append(fields, peaks, excluded)
    require(
        writer.size["q"] == n
        and writer.size["v"] == len(v.owner)
        and writer.size["s"] == int(archive.scans[-1])
        and writer.peaks == int(archive.peaks[-1]),
        "incomplete FIT alignment",
    )
    return origin


def _panel(writer, role, diag, info):
    v = RAW.resolve.load(role)["products"]
    two = RAW.dual.load(role, "products", bridge=v)
    inc = RAW.pages.load(role, v, two)
    x, batch, owners = RAW.prior.observations.observed(role)
    require(
        np.array_equal(v.source.owners, owners)
        and np.array_equal(inc.bridge.index, v.index[inc.origin])
        and (np.diff(inc.origin) >= 0).all()
        and info["axes"]["scans"] == metadata.sha(np.diff(x.scans)),
        "different panel occurrence assignment",
    )
    origin = _origin(v, v.source.groups, owners, two.sha256, v.sha256, v.menu)
    carriers = RAW.prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    data = rr.components(x, batch, carriers)
    source = match.profiles(v, batch, x, carriers)
    measurements = np.zeros((len(batch.mz), 5))
    measurements[:, 4] = np.repeat(carriers[:, 0], np.diff(x.peaks))
    archive = RAW._incidence(inc.bridge, inc.two, inc.occurrences, inc.isotope, inc.channel, measurements)
    start = np.searchsorted(inc.origin, np.arange(len(v.owner) + 1))
    rows = np.arange(len(v.owner), dtype=np.int32)
    off, events = rr.reference(rows, start, K, data.row, archive)
    fields, peaks, excluded = _pack(batch, v, data, source, carriers, diag, v.source.groups, off, events)
    writer.append(fields, peaks, excluded)
    return origin


class Writer:
    def __init__(self, folder):
        self.folder = folder
        self.size = dict(q=0, v=0, c=0, m=0, s=0, e=0)
        self.limits = dict(slot=0, owner=0, degree=0, components=0)
        self.windows = np.zeros(3, dtype=np.int64)
        self.chemistry = np.zeros(3, dtype=np.int64)
        self.joint = np.zeros(3, dtype=np.int64)
        self.peaks = self.excluded = self.bytes = 0
        self.clock = perf_counter()
        self.schema = layout(1, 1, 1, 2, 1, 1)
        self.hashes = {k: hashlib.sha256() for k in self.schema}
        self.pointer = dict(off="e", axis="c", starts="m", scans="s")
        for k in self.pointer:
            self._write(k, np.zeros(1, np.int32))

    def _write(self, key, array):
        raw = np.ascontiguousarray(array)
        if not raw.size:
            return
        self.hashes[key].update(raw)
        with (self.folder / key).open("ab", buffering=0) as out:
            require(out.write(raw) == raw.nbytes, "short event write")
        self.bytes += raw.nbytes

    def append(self, values, n, excluded):
        s = self.size
        require(set(values) == set(self.schema), "missing recurrent columns")
        dims = dict(
            q=len(values["axis"]) - 1,
            v=len(values["owner"]),
            c=len(values["context"]),
            m=len(values["mark"]),
            s=len(values["scan"]),
            e=len(values["events"]),
        )
        require(
            len(values["off"]) == dims["v"] * K + 1
            and len(values["scans"]) == dims["q"] + 1
            and len(values["starts"]) == dims["c"] + 1
            and all(s[k] + dims[k] < 2**31 for k in s),
            "changed component extent",
        )
        off = values["off"]
        sizes = np.bincount(values["owner"], weights=np.diff(off[::K]), minlength=dims["q"])
        self.limits["owner"] = max(self.limits["owner"], int(sizes.max(initial=0)))
        self.limits["slot"] = max(self.limits["slot"], int(np.diff(off).max(initial=0)))
        self.limits["degree"] = max(self.limits["degree"], int(np.diff(values["starts"]).max(initial=0)))
        self.limits["components"] = max(
            self.limits["components"], int(np.diff(values["axis"]).max(initial=0))
        )
        events = values["events"]
        self.windows += np.bincount(events[:, 5] & 3, minlength=3)
        self.chemistry += [
            np.count_nonzero(events[:, 2] >= 128),
            np.count_nonzero(events[:, 5] & 12),
            np.count_nonzero(events[:, 11] & 32),
        ]
        self.joint += values["support"].sum(0, dtype=np.int64)
        for name, array in values.items():
            dtype, shape = self.schema[name]
            require(
                array.dtype == np.dtype(dtype) and array.shape[1:] == shape[1:], "wrong event field " + name
            )
            if name in self.pointer:
                target = self.pointer[name]
                require(
                    array[0] == 0 and array[-1] == dims[target] and (np.diff(array) >= 0).all(), "bad offset"
                )
                array = array[1:] + s[target]
            elif name == "owner":
                array = array + s["q"]
            elif name in ("member_scan", "occurrence"):
                array = array + (self.peaks if name == "occurrence" else s["s"])
            self._write(name, array)
        before = s["q"]
        for key, value in dims.items():
            s[key] += value
        self.peaks += n
        self.excluded += excluded
        if not before or before // 4096 != s["q"] // 4096:
            print("projected", s, round(perf_counter() - self.clock, 3), usage.process(), flush=True)

    def finish(self, origin):
        files = {}
        for name, (dtype, shape) in layout(**self.size).items():
            path = self.folder / name
            require(path.stat().st_size == np.prod(shape) * np.dtype(dtype).itemsize, "wrong file shape")
            path.chmod(0o444)
            files[name] = self.hashes[name].hexdigest()
        require(files["owner"] == origin["virtual"], "different virtual table")
        stats = dict(
            peaks=self.peaks,
            excluded=self.excluded,
            limits=self.limits,
            windows=self.windows.tolist(),
            support=self.joint.tolist(),
            kinds=self.chemistry.tolist(),
            bytes=self.bytes,
            elapsed=perf_counter() - self.clock,
        )
        return dict(origin=origin, size=self.size, files=files, stats=stats)


def issue(role, scope):
    proof = binding(role)
    destination = ROOT / role
    require(not destination.exists(), "already issued")
    _, diag, info = RAW.calibration.load(RAW.CALIBRATION, role)
    with TemporaryDirectory(dir=ROOT) as scratch:
        stage = Path(scratch)
        writer = Writer(stage)
        origin = _training(writer, diag, info) if role == "fit" else _panel(writer, role, diag, info)
        payload = writer.finish(origin)
        require(proof == binding(role), "changed recurrent producer")
        payload.update(binding=proof, usage=usage.process(), scope=scope.report())
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
        receipt.chmod(0o444)
        pin = metadata.digest(receipt)
        stage.rename(destination)
    print("signed", role, pin, payload["size"], payload["stats"], payload["usage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "panels"))
    role = parser.parse_args().role
    with usage.Scope() as scope:
        for target in ROLES[1:] if role == "panels" else (role,):
            issue(target, scope)
    print(scope.report(), flush=True)
