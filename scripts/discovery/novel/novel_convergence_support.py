"""Screen each query's private opportunities across the full measured parent beam."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import convergent_support as kernel
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_scan as scan
from scripts.discovery import novel_parent_base as narrow
from scripts.discovery import unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = scan.ROOT
PROFILE = "322a548c180e1cbe02e9b3c86c788522a68ab878b04a02addd5e9f1c06772d95"
CLASSES = ("physical", "skeleton", "price", "independent")


def binding(screen):
    return dict(
        profile=PROFILE,
        screen=screen,
        reader=scan.binding(),
        control=narrow.PIN,
        executable=io.digest(__file__),
        support=io.digest(kernel.__file__),
        classes=list(CLASSES),
        allow_promotion=False,
        oracle_inventory=False,
    )


def sources(rows, screen):
    old, size, control = scan.prior(rows)
    a, sa, wa, profile = scan.load("profile", PROFILE)
    b, sb, wb, rest = scan.load("screen", screen)
    doc = read_receipt(ROOT / "screen.json", screen)
    require(doc["profile"] == PROFILE, "misaligned remaining groups")
    layer = np.full(len(rows["sid"]), -1, np.int8)
    start = np.empty(len(layer), np.int64)
    width = np.empty(len(layer), np.int32)
    for i, (eq, offset, n) in enumerate(
        ((old, np.r_[0, size.cumsum()[:-1]], size), (a, sa, wa), (b, sb, wb))
    ):
        require((layer[eq] < 0).all() and np.all(eq[1:] > eq[:-1]), "equation sources intersect")
        layer[eq] = i
        start[eq] = offset
        width[eq] = n
    require((layer >= 0).all() and (width >= 0).all(), "unexpanded graph")
    control.setflags(write=False)
    return layer, start, width, control, profile, rest


def run(screen):
    before = perf_counter()
    meta, rows = scan.source.load(scan.PIN)
    table = sources(rows, screen)
    _, links, _ = narrow.model.load(narrow.PIN)
    _, original, _, _ = narrow.graph.load(narrow.model.encoding.PIN)
    keys = original["digest"][links["slots"]]
    old = links["ptr"]
    ready = perf_counter()

    def one(i):
        return kernel.join(
            rows["ptr"][i],
            rows["ptr"][i + 1],
            rows["eq"],
            rows["score"],
            rows["skeleton"],
            *table,
            old[i],
            keys[old[i] : old[i + 1]],
        )

    data = [one(0)]
    warm = perf_counter()
    workers = grant()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        data.extend(unified_graphs.bounded(pool, ((i,) for i in range(1, meta["n"])), one, workers * 3))
    stopped = perf_counter()
    volumes = np.array([len(row[0]) for row in data])
    digest, prior, counts, power, request, move = (np.concatenate([row[i] for row in data]) for i in range(6))
    stats = np.array([row[-1] for row in data]).sum(0)
    del data
    ptr = np.r_[0, volumes.cumsum()]
    path = np.r_[0, counts[:, 0].cumsum()]
    wide = prior < 0
    require(
        np.array_equal(np.sort(prior[~wide]), np.arange(len(keys)))
        and np.array_equal(digest[~wide], keys[prior[~wide]])
        and path[-1] == len(request) == len(move)
        and (counts[wide, -1] >= 2).all()
        and np.array_equal(
            np.searchsorted(rows["ptr"][1:], request, side="right"),
            np.repeat(np.arange(meta["n"]), path[ptr[1:]] - path[ptr[:-1]]),
        ),
        "misaligned control drawing, path or owner",
    )
    dest = ROOT / "candidates.npz"
    with dest.open("xb") as f:
        np.savez(
            f,
            ptr=ptr,
            digest=digest,
            previous=prior,
            counts=counts,
            opportunity=power,
            path=path,
            request=request,
            move=move,
            legal=table[2],
        )
    new = np.unique(digest[wide])
    control = np.unique(digest[~wide])
    return dict(
        binding=binding(screen),
        sha=io.digest(dest),
        n=meta["n"],
        roles=meta["roles"],
        incidence=int(stats[0]),
        multi=stats[1:].tolist() + [int((counts[:, -1] >= 2).sum())],
        placements=len(digest),
        retained=int((~wide).sum()),
        new=int(wide.sum()),
        new_unique=len(new),
        reusable=int(np.isin(new, control).sum()),
        new_paths=int(counts[wide, 0].sum()),
        all_paths=len(request),
        counts=(counts[wide, :, None] >= np.array([2, 3, 5, 10, 20])).sum(0).tolist(),
        quantiles=np.percentile(volumes, [0, 25, 50, 75, 90, 99, 100]).tolist(),
        load_s=ready - before,
        warm_s=warm - ready,
        select_s=stopped - warm,
        save_s=perf_counter() - stopped,
    )


def load(pin):
    doc = read_receipt(ROOT / "candidates.json", pin)
    require(doc["binding"] == binding(doc["binding"]["screen"]), "changed convergence criteria")
    with np.load(checked(ROOT / "candidates.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        rows["ptr"][-1] == len(rows["digest"]) == doc["placements"]
        and rows["path"][-1] == len(rows["request"]) == len(rows["move"]) == doc["all_paths"],
        "changed parent addresses",
    )
    return doc, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.screen)
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("binding", "roles")})
    io.stamp(ROOT / "candidates.json", result)
