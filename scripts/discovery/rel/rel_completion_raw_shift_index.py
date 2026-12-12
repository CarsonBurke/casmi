"""Issue a query-independent relocation index and private sparse two-hop evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_shift as shift
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_physical_products as product
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery import rel_completion_raw_issue as base
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import unified_graphs
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_raw_shift_20261212")
FIELDS = {"keys": "<u8", "info": "<u4", "price": "<f4"}


def binding():
    return dict(
        products=product.PRODUCTS,
        code=grammar.digest(__file__),
        kernel=grammar.digest(shift.__file__),
        raw=base.PIN,
        allow_promotion=False,
        oracle_inventory=False,
    )


def sources(profile):
    offers, doc = product.gate.load(product.PRODUCTS)
    q, meta = caps.data(base.PIN)
    rows = []
    for role in supply.ROLES:
        m = offers[role]["products"]
        require(doc["roles"][role]["owners"] == meta["roles"][role]["owners"], "different query order")
        row = m.sid
        if profile:
            use = np.linspace(0, len(row) - 1, 26, dtype=int)
            row = np.where(np.isin(np.arange(len(row)), use)[:, None], row, -1)
        rows.append(row)
    sid = np.concatenate(rows)
    valid = np.flatnonzero(sid.ravel() >= 0)
    position = valid[np.argsort(sid.ravel()[valid], kind="stable")]
    unique, start = np.unique(sid.ravel()[position], return_index=True)
    return q[:, :2048].copy(), dict(
        sid=sid, physical=unique, start=np.r_[start, len(position)], position=position
    )


def write(root, profile):
    t = perf_counter()
    q, out = sources(profile)
    columns = grammar.model.store_columns()
    users = out["position"] // 128
    physical = out["physical"]
    start = out["start"]
    require(out["sid"].shape == (len(q), 128) and np.all(columns["status"][physical] == 0), "missing graph")
    cache.release_random()

    def block(a, b):
        n = np.empty(b - a, np.int64)
        arrays = [[], [], []]
        for k in range(a, b):
            raw = grammar.graph_arrays(columns, physical[k])
            tags, code, scores = shift.expand(*raw, q, users[start[k] : start[k + 1]])
            n[k - a] = len(tags)
            for y, z in zip(arrays, (tags, code, scores.ravel()), strict=True):
                y.append(z)
        return n, [np.concatenate(v) for v in arrays]

    ready = perf_counter()
    segments = []
    with ExitStack() as stack:
        streams = [stack.enter_context((root / name).open("xb")) for name in FIELDS]
        first = block(0, 1)

        def emit(result):
            n, arrays = result
            segments.append(n)
            for f, values in zip(streams, arrays, strict=True):
                f.write(values)
            if len(segments) % 256 == 0:
                cache.release_random()

        emit(first)
        compiled = perf_counter()
        workers = grant()
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        jobs = ((a, min(a + 64, len(physical))) for a in range(1, len(physical), 64))
        for result in unified_graphs.bounded(pool, jobs, block, 3 * workers):
            emit(result)
    cache.release_random()
    completed = perf_counter()
    lengths = np.concatenate(segments)
    out.update(offset=np.r_[0, lengths.cumsum()], ptr=np.r_[0, np.cumsum(lengths * np.diff(start))])
    sizes = dict(keys=out["offset"][-1], info=out["offset"][-1], price=out["ptr"][-1])
    for k, kind in FIELDS.items():
        require((root / k).stat().st_size == np.dtype(kind).itemsize * sizes[k], "changed field extents")
    with (root / "index.npz").open("xb") as f:
        np.savez(f, **out)
    sha = {k: grammar.digest(root / k) for k in (*FIELDS, "index.npz")}
    return dict(
        binding=binding(),
        files=sha,
        physical=len(physical),
        uses=len(users),
        numeric=int(sizes["price"]),
        actions=int(sizes["keys"] - len(physical)),
        read_s=ready - t,
        first_s=compiled - ready,
        project_s=completed - compiled,
        save_s=perf_counter() - completed,
    )


def load(pin):
    root = ROOT / "index"
    doc = source.read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == binding(), "foreign shift index")
    with np.load(checked(root / "index.npz", doc["files"]["index.npz"]), allow_pickle=False) as z:
        out = dict(z)
    out.update(
        {k: np.memmap(checked(root / k, doc["files"][k]), dtype=dt, mode="r") for k, dt in FIELDS.items()}
    )
    require(
        out["offset"][-1] == len(out["keys"]) == len(out["info"]) and out["ptr"][-1] == len(out["price"]),
        "incomplete shift index",
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("profile", "issue"))
    profile = p.parse_args().stage == "profile"
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        with usage.Scope() as scope:
            doc = write(stage, profile)
        doc.update(scope=scope.report(), usage=usage.process())
        print(doc)
        if not profile:
            grammar.stamp(stage / "receipt.json", doc)
            stage.rename(ROOT / "index")
