"""One fragment score per owner, with shared physical rows and private proposal lists."""

import json
import mmap
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_absent_issue as search
from scripts.discovery import inverse_writer_comp_issue as reuse
from scripts.discovery.frontier_real import require


def align(formula, lex, previous):
    """Insert empty cache intervals for previously unseen formulae, preserving all addresses."""
    prior = lex["formula"]
    inventory, remap = np.unique(np.vstack((prior, formula)), axis=0, return_inverse=True)
    old, group = np.split(remap.ravel(), [len(prior)])
    require(
        len(previous["off"]) == len(old) + 1
        and previous["off"][0] == 0
        and previous["off"][-1] == len(previous["exact"])
        and (np.diff(old) > 0).all()
        and np.array_equal(previous["group"], lex["group"]),
        "misaligned prior cache",
    )
    sizes = np.zeros(len(inventory), np.int64)
    sizes[old] = np.diff(previous["off"])
    # Only physical addresses can be reused. Never pass a cached owner's choices.
    base = {k: previous[k] for k in ("first", "last", "exact")}
    return inventory, dict(**base, off=np.r_[0, sizes.cumsum()], group=group)


def assemble(rows, fresh, left, right, base, packed, lex):
    """Resolve expand()'s negative local handles and impose bytewise certificate order."""
    selected = np.concatenate(list(rows.values()))
    reused = np.unique(selected[selected >= 0])
    n = len(fresh)
    old = np.r_[np.full(n, -1, dtype=np.int64), reused]
    exact = np.concatenate((fresh, base["exact"][reused]))
    features = np.empty((len(old), pack.bits.WIDTH), np.uint8)
    if n:
        features[:n] = pack.encode(lex["key"], lex["length"], left, right)
    features[n:] = packed[reused]
    # Both runs are internally sorted. A single source already has final order.
    if n and len(reused):
        view = exact.view(f"V{exact.shape[1] * exact.itemsize}").ravel()
        order = np.argsort(view)
        require((view[order[1:]] != view[order[:-1]]).all(), "duplicate physical product")
        exact, features, old = exact[order], features[order], old[order]
        inverse = np.argsort(order)
    else:
        inverse = np.arange(len(old))
    resolved = {}
    for i, ids in rows.items():
        local = np.where(ids < 0, -ids - 1, n + np.searchsorted(reused, ids))
        resolved[i] = np.sort(inverse[local])
    return resolved, exact, features, old


def bounded(pool, items, task, depth):
    """Keep only a bounded number of decoded groups outstanding, even behind a slow group."""
    pending = deque()
    for arg in items:
        pending.append(pool.submit(task, *arg))
        if len(pending) >= depth:
            yield pending.popleft().result()
    for future in pending:
        yield future.result()


def write(root, formula, prices, lex, previous, packed):
    inventory, base = align(formula, lex, previous)
    group = base["group"]
    active = np.bincount(group, minlength=len(inventory))
    index = wide.shape_index(lex["inventory"])
    options = enumerate(wide.pairs(index, inventory))
    tasks = ((k, pairs) for k, pairs in options if active[k])

    def project(k, pairs):
        rows, fresh, left, right = reuse.expand(base, lex, prices, k, index, pairs)
        return k, assemble(rows, fresh, left, right, base, packed, lex)

    sizes = np.zeros(len(inventory), np.int64)
    owner_slots = [None] * len(group)
    old = []
    total = pending_rows = 0
    workers = grant()
    with (
        (root / "exact.i32").open("xb") as certificates,
        (root / "bits.u8").open("xb") as features,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for k, (rows, exact, bits, cached) in bounded(pool, tasks, project, 3 * workers):
            for i, local in rows.items():
                owner_slots[i] = local + total
            old.append(cached)
            certificates.write(exact)
            features.write(bits)
            sizes[k] = len(exact)
            total += len(exact)
            pending_rows += len(rows)
            if pending_rows >= 128:
                # Each owner is consumed once. Drop clean read-only mappings, not file cache.
                for matrix in (prices, packed, previous["exact"]):
                    if isinstance(matrix, np.memmap) and matrix.mode == "r":
                        matrix._mmap.madvise(mmap.MADV_DONTNEED)
                pending_rows = 0

    return dict(
        ptr=np.r_[0, np.cumsum(list(map(len, owner_slots)))],
        slots=np.concatenate(owner_slots),
        old=np.concatenate(old),
        group=group,
        off=np.r_[0, sizes.cumsum()],
    )


def build(owners, formula, prices, root):
    """Project the best 1,024 decompositions for each owner. Keep empty menus."""
    lex = pack.load()
    require(
        owners.ndim == 1
        and len(owners) > 0
        and len(np.unique(owners)) == len(owners)
        and formula.shape == (len(owners), lex["formula"].shape[1])
        and formula.dtype.kind in "iu"
        and np.all((formula >= 0) & (formula <= np.iinfo(np.int16).max))
        and prices.shape == (len(owners), len(lex["key"]))
        and prices.dtype == np.float32
        and len(lex["key"]) < search.BASE,
        "invalid owner, formula or price axis",
    )
    previous = reuse.previous()
    receipt = (reuse.ROOT / "release.json").read_bytes()
    require(grammar.sha(receipt) == reuse.SUPPORT, "untrusted feature metadata")
    release = json.loads(receipt)
    path = reuse.ROOT / "bits.u8"
    require(
        release["vocab"] == pack.LEX
        and release["width"] == 2 * lex["key"].shape[1] + 1
        and release["projection"]["count"] == len(previous["exact"])
        and release["projection"]["sha"] == grammar.digest(path),
        "untrusted feature cache",
    )
    packed = np.memmap(path, mode="r", dtype=np.uint8, shape=(len(previous["exact"]), pack.bits.WIDTH))
    return write(root, formula, prices, lex, previous, packed)
