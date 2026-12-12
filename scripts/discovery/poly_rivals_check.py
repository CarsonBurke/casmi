"""Check every retained FIT rank and every postorder field against signed sources."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import poly_rivals as loader
from scripts.discovery import poly_rivals_build as build
from scripts.discovery import poly_tree_check as verify
from scripts.discovery.refit_model_data import digest, require, sha


def independent(menu, y, rows, view):
    # Stable lexicographic oracle sorts original live IDs, separately
    # checking the price cutoff prior to forcing in the positive.
    width = menu.valid.shape[1]
    forced = np.zeros(len(rows), bool)
    ranks = np.zeros(len(rows), np.int32)
    for i in range(0, len(rows), 2048):
        owner = rows[i : i + 2048]
        valid = menu.valid[owner]
        identity = np.broadcast_to(np.arange(width), valid.shape)
        order = np.lexsort((identity, -menu.price[owner], ~valid), axis=1)
        target = y.target[owner]
        rank = (order == target[:, None]).argmax(1)
        ranks[i : i + len(owner)] = rank
        add = rank >= 15
        forced[i : i + len(owner)] = add
        top = order[:, :15]
        top[add, -1] = target[add]
        expected = np.where(np.take_along_axis(valid, top, 1), owner[:, None] * width + top, -1)
        require(np.array_equal(view[i : i + len(owner)], expected), "price order drift")
    return dict(
        forced_train=int(forced[y.train[rows]].sum()),
        forced_validation=int(forced[y.validation[rows]].sum()),
        natural_last=int((ranks == 14).sum()),
        rank_histogram=np.bincount(ranks, minlength=width).tolist(),
    )


def replay(pool):
    release = build.read_receipt(loader.ROOT / "receipt.json", loader.PIN)
    require(release["binding"] == build.binding(), "changed projection")
    menu, y = build.source.menus.fit()
    rows = np.flatnonzero(y.train | y.validation)
    pos = loader.positions(menu, y)
    require(
        pos.dtype == np.int64
        and pos.shape == (65960, 15)
        and sha(rows) == release["owners"]
        and sha(pos) == release["positions"],
        "wrong training axis",
    )
    details = independent(menu, y, rows, pos)
    require(
        all(details[k] == release["stats"][k] for k in ("forced_train", "forced_validation")),
        "different answer policy",
    )
    index, graph = build.source.context(pool, menu)
    old, _ = build.positive(menu, y)
    del menu, y
    native = tuple(np.asarray(a, dtype=np.int32) for a in graph)
    for x in native:
        x.setflags(write=False)
    ao, bo, bonds = native
    trees = loader.load("cpu")
    live = np.sort(pos[pos >= 0])
    require(np.array_equal(trees.position.numpy()[1:], live), "unsupported drawing")
    prior = np.searchsorted(live, old.position[1:]) + 1
    require(
        np.array_equal(trees.words.numpy()[: len(old.words)], old.words)
        and np.array_equal(trees.start.numpy()[prior], old.start[1:])
        and np.array_equal(trees.size.numpy()[prior], old.size[1:]),
        "positive drift",
    )
    ids = index[live]
    graph_ids, first, restore = np.unique(ids, return_index=True, return_inverse=True)
    offset = trees.start.numpy()[1:]
    size = trees.size.numpy()[1:]
    require(
        np.array_equal(offset[first][restore], offset) and np.array_equal(size[first][restore], size),
        "duplicate graph drift",
    )
    n = ao[ids + 1] - ao[ids]
    require(np.array_equal(trees.lengths(torch.from_numpy(live)).numpy(), n), "length drift")
    # Every cyclic variant must be a different tree except sole triangles.
    typed, select = np.unique(offset, return_index=True)
    hist, triangles = verify.diversity(typed, size[select], trees.words.numpy(), ids[select], bo, bonds)
    require(
        len(graph_ids) == release["stats"]["native"] and hist[3] == triangles and hist[2] == 0,
        "unexpected spanning diversity",
    )
    print("oracles", len(graph_ids), hist.tolist(), triangles, usage.process(), flush=True)
    # Width buckets avoid reading padding beyond each local tile. Reorder
    # physical positions to expose any implicit reliance on sorted lookups.
    order = np.argsort(n, kind="stable")
    maximum = np.zeros((4, 2), np.int32)
    start = perf_counter()
    for i in range(0, len(order), 2048):
        take = order[i : i + 2048]
        width = int(n[take[-1]])
        p = torch.from_numpy(live[take])
        variant = torch.arange(len(p)) % 4
        variable = trees.gather(p, width, variant)
        for k in range(4):
            fixed = trees.gather(p, width, k)
            use = variant == k
            for f, v in zip(fixed, variable, strict=True):
                require(
                    f.is_contiguous()
                    and v.is_contiguous()
                    and f.dtype == v.dtype == torch.int32
                    and torch.equal(f[use], v[use]),
                    "variant drift",
                )
            summary = verify.check(ids[take], *native, *(a.numpy() for a in fixed))
            maximum[k] = np.maximum(maximum[k], summary)
        if i == 0:
            print("first 2048", perf_counter() - start, flush=True)
    require(maximum[:, 0].tolist() == release["stats"]["combined_stack"], "stack drift")
    return dict(
        **details,
        slots=len(live),
        native=len(graph_ids),
        rows=len(typed),
        distinct=hist.tolist(),
        triangles=triangles,
        stack=maximum[:, 0].tolist(),
        children=maximum[:, 1].tolist(),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(2) as pool:
        output = replay(pool)
        print({k: v for k, v in output.items() if k != "rank_histogram"})
        build.archive.publish(
            loader.ROOT / "audit.json",
            scope,
            receipt=loader.PIN,
            loader=digest(loader.__file__),
            operator=digest(__file__),
            native=digest(verify.__file__),
            audit=output,
            allow_evaluation=False,
            allow_promotion=False,
        )
