"""Pack only the authenticated 42022 physical slots into circuit inputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import cluster_order as io
from scripts.discovery import cluster_order_native as native
from scripts.discovery import poly_tree as tree
from scripts.discovery import poly_tree_build as source
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def binding():
    return dict(
        schedule=tree.PIN,
        operator=digest(native.__file__),
        builder=digest(__file__),
        source=digest(source.__file__),
    )


def original(role, inputs, doc):
    positions, source_ids, graph, spec = inputs
    prior = doc["roles"][role]
    require(all(prior[k] == v for k, v in spec.items()), "prior exposure drift")
    sort = np.argsort(positions)
    slots = positions[sort].astype(np.int32)
    with np.load(checked(tree.ROOT / f"{role}.npz", prior["pin"]), allow_pickle=False) as f:
        require(np.array_equal(slots, f["position"][1:]), "different native slot order")
        n = np.abs(f["size"][1:])
    ids = source_ids[sort]
    ao, bo, bonds = (np.asarray(x, dtype=np.int32) for x in graph)
    for field in (ao, bo, bonds):
        field.setflags(write=False)
    require(
        ids.min() > 0
        and ids.max() + 1 < len(ao)
        and len(ao) == len(bo)
        and bo[-1] == len(bonds)
        and np.array_equal(n, ao[ids + 1] - ao[ids]),
        "bad native extents",
    )
    return slots, ids, (ao, bo, bonds)


def offsets(sizes):
    return np.r_[np.int32(0), sizes.cumsum(dtype=np.int32)]


def lookup(source, sizes):
    ptr = offsets(sizes)
    index = np.repeat(source - ptr[:-1], sizes) + np.arange(ptr[-1], dtype=np.int32)
    return ptr, index


def solve(pool, slots, graph_ids, graph):
    started = perf_counter()
    ao, bo, bond = graph
    ids, restore = np.unique(graph_ids, return_inverse=True)
    n = ao[ids + 1] - ao[ids]
    offset = offsets(n)
    out = np.empty(offset[-1], np.uint8)
    stats = np.empty((len(ids), 11), np.int64)

    def work(i):
        native.project(i, min(i + 1024, len(ids)), ids, ao, bo, bond, offset, out, stats)

    work(0)
    print("profile", min(len(ids), 1024), perf_counter() - started, flush=True)
    list(pool.map(work, range(1024, len(ids), 1024)))
    a, atoms = lookup(offset[restore], n[restore])
    b, edges = lookup(bo[graph_ids], bo[graph_ids + 1] - bo[graph_ids])
    words = bond[edges]
    measured = stats[restore]
    arrays = io.Graphs(
        slots,
        a,
        b,
        (words & 255).astype(np.uint8),
        ((words >> 8) & 255).astype(np.uint8),
        out[atoms],
        measured[:, 0].astype(np.uint8),
    )
    return arrays, measured, dict(drawings=len(ids), seconds=perf_counter() - started)


def summary(stats):
    width, volume, total, peak, lower, plain, basevolume, basetotal, basepeak, raw, method = stats.T

    def hist(x):
        return np.bincount(x).tolist()

    return dict(
        width=hist(width),
        lower=hist(lower),
        unresolved=hist(width[lower != width]),
        baseline=hist(plain),
        selector=hist(method),
        volume=int(volume.sum()),
        basevolume=int(basevolume.sum()),
        neighbors=int(total.sum()),
        base_neighbors=int(basetotal.sum()),
        peak=int(peak.sum()),
        raw_peak=int(raw.sum()),
        base_peak=int(basepeak.sum()),
        max_peak=int(peak.max()),
        raw_max=int(raw.max()),
        baseline_max=int(basepeak.max()),
    )


def save(root, role, arrays):
    path = root / f"{role}.bin"
    n, a, e = len(arrays.position), len(arrays.order), len(arrays.src)
    with path.open("xb") as f:
        np.array([n, a, e], "<i4").tofile(f)
        for x in arrays:
            x.tofile(f)
    path.chmod(0o444)
    check = io.decode(np.memmap(path, dtype=np.uint8, mode="r"))
    require(
        all(np.array_equal(left, right) for left, right in zip(arrays, check, strict=True)),
        "binary replay drift",
    )
    return dict(
        file=digest(path),
        positions=sha(arrays.position),
        slots=n,
        atoms=a,
        bonds=e,
        bytes=path.stat().st_size,
    )


def panels(pool, doc):
    require(
        doc["binding"] == source.binding() and not doc["allow_evaluation"] and not doc["allow_promotion"],
        "changed native axes",
    )
    axes = read_receipt(source.RELEASE, source.ISSUE)["panels"]
    yield "fit", original("fit", source.fit(pool), doc)
    for group in (source.products(pool, axes), source.alternatives(axes)):
        for role, inputs in group:
            yield role, original(role, inputs, doc)
            del inputs


def run(pool, root, scope):
    spec = binding()
    doc = read_receipt(tree.ROOT / "receipt.json", tree.PIN)
    result = {}
    for role, inputs in panels(pool, doc):
        arrays, stats, report = solve(pool, *inputs)
        result[role] = dict(**report, **summary(stats), **save(root, role, arrays))
        print(role, result[role], usage.process(), flush=True)
        del inputs, arrays, stats
    require(spec == binding() and set(result) == set(io.ROLES), "role drift")
    archive.publish(
        root / "receipt.json",
        scope,
        schema=1,
        binding=spec,
        roles=result,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 3)) as pool:
        io.ROOT.mkdir(exist_ok=True)
        require(not any(io.ROOT.iterdir()), "nonempty order root")
        with TemporaryDirectory(dir=io.ROOT) as tmp:
            root = Path(tmp)
            run(pool, root, scope)
            for file in sorted(root.iterdir(), key=lambda p: p.suffix == ".json"):
                file.rename(io.ROOT / file.name)
