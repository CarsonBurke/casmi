"""Seal acquisition matches without opening any answer or candidate support."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory as matcher
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import fit_projection, panel_spectra, rel_ions
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_analog_memory_20261212")
FIELDS = dict(rows=("<i4", ()), features=("<f4", (len(matcher.MATCH),)), assignments=("i1", (matcher.PEAKS,)))


def binding(role):
    require(role in ("fit", "receiver"), "unknown query role")
    return dict(
        schema="casmi.analog.measured.v1",
        role=role,
        query=getattr(rel_ions, role.upper()),
        donors=rel_ions.FIT,
        projection=fit_projection.RECEIPT_SHA,
        physical=panel_spectra.RECEIPT_SHA,
        routes=inputs.ROUTES,
        reader=data.digest(matcher.__file__),
        physical_loader=data.digest(inputs.__file__),
        copy=data.digest(matcher.ref.__file__),
        producer=data.digest(__file__),
        table=list(matcher.MATCH),
        depth=matcher.PRE,
        keep=matcher.KEEP,
        allow_promotion=False,
    )


def validate(output, q, donors, routes, role):
    n = len(q.owners)
    for name, (dtype, tail) in FIELDS.items():
        x = getattr(output, name)
        require(x.shape == (n, matcher.KEEP, *tail) and x.dtype == np.dtype(dtype), "bad retrieval shape")
    rows, features, aligned = output.rows, output.features, output.assignments
    live = rows >= 0
    require(
        (rows >= -1).all() and (rows < len(donors)).all() and not (live[:, 1:] & ~live[:, :-1]).any(),
        "invalid visible owner",
    )
    ordered = np.sort(rows, axis=1)
    require(((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] == -1)).all(), "repeated donor")
    if role == "fit":
        require((~live | (routes[:, None] != routes[rows])).all(), "donor from own family complement")
    count = np.count_nonzero(aligned, axis=2)
    total = features[:, :, 0] + features[:, :, 1]
    require(
        np.isfinite(features).all()
        and (features >= 0).all()
        and not features[~live].any()
        and np.array_equal(count, features[:, :, 3])
        and np.array_equal(live, count > 0)
        and (total <= 1.000001).all()
        and (total[:, 1:] <= total[:, :-1] + 1e-6).all()
        and (features[:, :, 2] <= total + 1e-6).all(),
        "inconsistent allocation",
    )
    for start in range(0, n, 2048):
        sect = slice(start, start + 2048)
        codes = aligned[sect].astype(np.int16)
        indices = np.abs(codes)
        unique = np.sort(indices, axis=-1)
        require(
            (unique <= matcher.PEAKS).all()
            and ((np.diff(unique, axis=-1) != 0) | (unique[..., 1:] == 0)).all(),
            "reused reference peak",
        )
        active = indices > 0
        ri, rj, rp = np.nonzero(active)
        block = q.values[sect][ri, rp]
        ref = donors.values[rows[sect][ri, rj], indices[active] - 1]
        c = (codes[active] < 0).astype(np.intp)
        m = np.arange(len(c))
        delta = np.abs(block[m, c] - ref[m, c])
        require(
            (
                (ref[:, 7] == block[:, 7])
                & (ref[:, 1] > matcher.ref.FRAG_MARGIN)
                & (block[:, 1] > matcher.ref.FRAG_MARGIN)
                & (delta <= np.maximum(0.01, block[m, c] * 1e-5) + 1e-6)
            ).all(),
            "wrong channel, mass or carrier assignment",
        )


def retrieve(index, q, d, qp, dp, raw_q, raw_d, ids):
    begin = perf_counter()
    selected, priority = matcher.lookup(index, qp, ids)
    mark = perf_counter()
    output = matcher.select(ids, selected, q.values, d.values, qp, dp, raw_q, raw_d, priority)
    metrics = dict(
        queries=len(ids),
        donors=len(index.rows),
        positions=len(index.owner),
        coarse_s=mark - begin,
        align_s=perf_counter() - mark,
        copies=int(output.copies.sum()),
        reached=int((output.rows >= 0).any(1).sum()),
        direct=float(output.features[:, 0, 0].mean()),
        shifted=float(output.features[:, 0, 1].mean()),
    )
    print("Alignment", metrics, flush=True)
    return output, metrics


def publish(role, output, q, donors, routes, history, scope):
    validate(output, q, donors, routes, role)
    root = ROOT / role
    require(not root.exists() and not root.is_symlink(), "existing measured role")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "selection"
        stage.mkdir()
        arrays = {name: getattr(output, name) for name in FIELDS}
        for key, value in arrays.items():
            value.tofile(stage / key)
        proof = dict(
            binding=binding(role),
            owners=data.sha(q.owners),
            files={k: data.sha(v) for k, v in arrays.items()},
            profile=history,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(proof, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    print("Sealed", role, data.digest(root / "receipt.json"), flush=True)


def load(role, pin):
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {*FIELDS, "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unsafe measured role",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed measured release")
    doc = json.loads(raw)
    require(doc["binding"] == binding(role), "wrong role or retrieval method")
    n = {"fit": 70902, "receiver": 18038}[role]
    arrays = {}
    for k, (dt, tail) in FIELDS.items():
        path = root / k
        shape = (n, matcher.KEEP, *tail)
        require(path.stat().st_size == int(np.prod(shape)) * np.dtype(dt).itemsize, "bad measured bytes")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == doc["files"][k], "changed measured bytes")
        arrays[k] = np.frombuffer(raw, dt).reshape(shape)
    return matcher.Neighbors(**arrays, copies=None)


def run(profile, scope):
    ROOT.mkdir(exist_ok=True)
    owners, routes = inputs.groups()
    d = rel_ions.load_fit()
    require(np.array_equal(owners, d.owners), "different FIT donors")
    raw_d = inputs.Raw.from_role("fit", owners)
    begin = perf_counter()
    dp = matcher.project(d.values)
    print("Reference", perf_counter() - begin, flush=True)
    if not profile:
        output = matcher.Neighbors(
            *(np.zeros((len(d), matcher.KEEP, *tail), dtype) for dtype, tail in FIELDS.values()), None
        )
        stats = []
        for fold in (0, 1):
            ids = np.flatnonzero(routes == fold)
            index = matcher.make_index(dp, np.flatnonzero(routes != fold))
            step, cost = retrieve(index, d, d, dp, dp, raw_d, raw_d, ids)
            for k in FIELDS:
                getattr(output, k)[ids] = getattr(step, k)
            stats.append(cost)
            del index, step
        publish("fit", output, d, d, routes, stats, scope)
        del output
    q = rel_ions.load_receiver()
    raw_q = inputs.Raw.from_role("receiver", q.owners)
    ids = np.linspace(0, len(q) - 1, 1024).round().astype(np.int64) if profile else np.arange(len(q))
    qp = matcher.project(q.values)
    begin = perf_counter()
    index = matcher.make_index(dp, np.arange(len(d)))
    print("Index", perf_counter() - begin, flush=True)
    output, cost = retrieve(index, q, d, qp, dp, raw_q, raw_d, ids)
    if not profile:
        publish("receiver", output, q, d, routes, [cost], scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.mode == "profile", scope)
    print(usage.process(), scope.report())
