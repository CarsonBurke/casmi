"""Realize all nominated operators once and merge independent canonical witnesses."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import local_drawings as draw
from casmi.structure import certify
from scripts.discovery import analog_parent as engine
from scripts.discovery import observed_writer_control as ctrl
from scripts.discovery import valence_guided as guided
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "717d455593b73ef77022b2c6b136c572e9e30e71996d9567617bfda94f91e890"
io = guided.io
graphs = guided.graphs
ROOT = guided.ROOT


def binding():
    return dict(
        nominations=PIN,
        program=digest(__file__),
        inventory=ctrl.PIN,
        graph=ctrl.GRAPH,
        law=digest(graphs.__file__),
        engine=digest(engine.__file__),
        earlier=guided.binding(),
    )


def nominations():
    rec = read_receipt(ROOT / "receipt.json", PIN)
    require(rec["binding"] == guided.binding(), "foreign sources")
    parts = []
    owners = {}
    for role in io.ROLES:
        item = rec["reports"][role]
        x = io.load(ROOT / (role + ".npz"), item["payload"])
        require(
            item["owners"] == sha(x.owners) and np.isfinite(x.native + x.evidence + x.sim).all(),
            "bad nomination",
        )
        parts.append(x)
        owners[role] = len(x.owners)
    code = np.concatenate([x.sid.astype(np.int64) * guided.WIDTH + x.shift for x in parts])
    codes, index = np.unique(code, return_inverse=True)
    sid, shift = np.divmod(codes, guided.WIDTH)
    require(len(codes) == rec["unique"], "inconsistent equations")
    ptr = np.r_[0, np.cumsum(np.concatenate([np.diff(x.ptr) for x in parts]))]
    return dict(
        sid=sid.astype(np.int32),
        shift=shift.astype(np.int16),
        eq=index.ravel().astype(np.int32),
        ptr=ptr,
        **{k: np.concatenate([getattr(x, k) for x in parts]) for k in ("mask", "native", "sim", "evidence")},
    ), owners


@njit(cache=True, nogil=True)
def counts(index, shift, native):
    result = np.zeros(len(index) + 1, np.int64)
    for i, row in enumerate(index):
        z, e, b = graphs._native(row, *native)
        k = shift[i]
        rules = graphs.products.RULE[graphs.products.OFF[k] : graphs.products.OFF[k + 1]]
        result[i + 1] = result[i] + len(graphs.law._sites(z, e, b, rules))
    return result


def certify_chunk(left, index, shift, native):
    ptr = counts(index, shift, native)
    return engine._packed_exact(index, shift, native, ptr, np.ones(ptr[-1], bool))


def products(rows, grid):
    source = SimpleNamespace(graph=ctrl.mount.CATALOGUE / "graph", graph_pin=ctrl.GRAPH)
    start = perf_counter()
    stream = engine._native_blocks(source, rows)
    with ThreadPoolExecutor(grant()) as pool:
        chunks = list(engine._bounded(pool, stream, certify_chunk, grant() * 2))
    widths, legal, lengths, keys = [np.concatenate([x[i] for x in chunks]) for i in range(4)]
    require(
        np.array_equal(widths, legal) and len(widths) == len(rows["sid"]) and widths.sum() == len(keys),
        "incomplete siblings",
    )
    report = dict(
        certified=sum(x[5] for x in chunks),
        refused=sum(x[6] for x in chunks),
        physical_actions=len(keys),
        seconds=perf_counter() - start,
    )
    print("certified", report, flush=True)
    off = np.r_[0, lengths.cumsum()]
    words = np.empty(off[-1], np.int32)
    cursor = 0
    for item in chunks:
        n = int(item[2].sum())
        if n:
            words[cursor : cursor + n] = np.frombuffer(pa.decompress(item[4], n * 4, codec="zstd"), np.int32)
            cursor += n
    del chunks
    take, index = draw.collapse(words, off, keys)
    raw, size = draw.trim(words, off, take)
    del words, off
    ptr = np.r_[0, size.cumsum()]
    formula = graphs.formulas(raw, ptr)
    group = np.searchsorted(grid.off, rows["sid"], side="right") - 1
    expected = grid.formula[group].astype(np.int16) + engine.law.law.DELTA[rows["shift"]]
    require(np.array_equal(formula[index], np.repeat(expected, widths, axis=0)), "wrong target inventory")
    report.update(distinct=len(take), seconds=perf_counter() - start)
    print("confirmed", report, flush=True)
    return dict(ptr=np.r_[0, widths.cumsum()], slots=index, raw=raw, off=ptr, digest=keys[take]), report


def links(x, rows, owners, inventory):
    """Collapse shared sites once per query while retaining the provenance of every vote."""
    keys, req = engine.law._incidence(rows["ptr"], rows["eq"], x["ptr"], x["slots"])
    index = np.argsort(keys, kind="stable")
    distinct, first = np.unique(keys[index], return_index=True)
    who, slot = np.divmod(distinct, 1 << 32)
    masks = rows["mask"][req[index]]
    evidence = rows["evidence"][req[index]]
    width = np.diff(x["ptr"])[rows["eq"][req[index]]]
    mode = np.bitwise_or.reduceat(masks, first)
    precursor = np.maximum.reduceat(evidence, first)
    weights = np.stack([np.add.reduceat(((masks & k) != 0) / width, first) for k in (1, 2, 4, 8, 15)], axis=1)
    del index, keys, req, distinct, width, masks, evidence
    current = 0
    valid = np.zeros(len(who), bool)
    for role, n in owners.items():
        begin, end = np.searchsorted(who, [current, current + n])
        current += n
        table = ctrl.reader.Table(
            inventory.tags,
            inventory.grid,
            ctrl.observed_search.exclusions(role),
            inventory.path,
            inventory.pin,
        )
        active, local = np.unique(slot[begin:end], return_inverse=True)
        raw, size = draw.trim(x["raw"], x["off"], active)
        used = table.listed(x["digest"][active], raw, np.r_[0, size.cumsum()])
        valid[begin:end] = ~used[local.ravel()]
        print(
            role,
            "unique",
            len(active),
            "listed",
            int(used.sum()),
            "unlisted occurrences",
            int(valid[begin:end].sum()),
            flush=True,
        )
        del raw, size
    take, slots = np.unique(slot[valid], return_inverse=True)
    require(len(take) <= 3800000 and (weights[valid, -1] > 0).all(), "capacity")
    raw, size = draw.trim(x["raw"], x["off"], take)
    return dict(
        raw=raw,
        off=np.r_[0, size.cumsum()],
        digest=x["digest"][take],
        owner=who[valid].astype(np.int32),
        slots=slots.ravel().astype(np.int32),
        mode=mode[valid],
        precursor=precursor[valid],
        weights=weights[valid].astype(np.float32),
    )


@njit(cache=True, nogil=True)
def skeleton(raw, off, ids):
    sk = np.zeros(len(ids), np.uint64)
    for i, j in enumerate(ids):
        z, e, _ = draw.graph(raw[off[j] : off[j + 1]])
        code = certify.skeleton_certificate(z & 255, e)
        if len(code):
            sk[i] = certify.digest(code)
    return sk


def features(raw, off, ids):
    return graphs.encode(raw, off, ids), skeleton(raw, off, ids)


def run(folder):
    start = perf_counter()
    rows, owners = nominations()
    grid = ctrl.observed_search.catalogue()
    x, report = products(rows, grid)
    inventory = ctrl.reader.Table.read(
        ctrl.ASSET, ctrl.PIN, grid, ctrl.reader.exclusions([]), ctrl.mount.CATALOGUE / "graph", ctrl.GRAPH
    )
    y = links(x, rows, owners, inventory)
    del x, rows, inventory, grid
    report.update(active=len(y["digest"]), total=len(y["slots"]), geometry_s=perf_counter() - start)
    ids = np.arange(len(y["digest"]), dtype=np.int32)
    print("features", report, flush=True)
    with (folder / "bits").open("xb") as stream, ThreadPoolExecutor(grant()) as pool:
        batches = ((y["raw"], y["off"], ids[k : k + 2048]) for k in range(0, len(ids), 2048))
        sk = []
        for bits, s in engine._bounded(pool, batches, features, grant() * 2):
            bits.tofile(stream)
            sk.append(s)
        require(stream.tell() == len(ids) * 1152, "missing features")
    y["sk"] = np.concatenate(sk)
    y.pop("raw").tofile(folder / "data")
    payload = io.save(folder / "ledger.npz", **y)
    return dict(
        binding=binding(),
        payload=payload,
        raw=digest(folder / "data"),
        bits=digest(folder / "bits"),
        owners=owners,
        report=report,
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "products"
        folder.mkdir()
        doc = run(folder)
        io.publish(folder / "receipt.json", scope, **doc)
        folder.rename(ROOT / "products")
