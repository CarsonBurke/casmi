"""Reuse complete historical banks by literal drawing and partial exact masks by cache row."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit

from casmi import heavy_overlay
from scripts.discovery import atom_three_plan as plan
from scripts.discovery.refit_model_data import require

PLAN = "a8f5fb3339de8fbaf6529f5e1a8fdc0e1895893dde757b997329e6549a1ebbfc"
NEAR = Path("data/tmp/specreader_frag_nearfirst_20261128/drawings")
QUARTER = Path("data/tmp/specreader_frag_quarter_20261128/drawings")
ROSTER = Path("data/tmp/ranker_union_20261128/specreader-hard-negatives/packed/fold-0/negatives.parquet")
OLD = Path("data/e2s/kmine2")


def load():
    doc = plan.read_receipt(plan.ROOT / "plan.json", PLAN)
    require(doc["binding"] == plan.binding(), "changed addresses")
    return doc, plan.archive.load(plan.ROOT / "plan.npz", doc["sha256"])


def roles(x):
    i = 0
    for role in plan.ROLES:
        ids = getattr(x, role + "_ids")
        yield role, ids, x.index[i : i + len(ids)]
        i += len(ids)


@njit(cache=True)
def _copy(ids, key, at, off, words, dest, base):
    for j, d in enumerate(ids):
        k = key[j]
        a, b = off[d], off[d + 1]
        if k >= base:
            at[k + 1] = at[k] + (b - a)
            if at[k + 1] > len(dest):
                raise ValueError("short graph buffer")
            dest[at[k] : at[k + 1]] = words[a:b]
        else:
            if b - a != at[k + 1] - at[k]:
                raise ValueError("graph alias size")
            for p in range(b - a):
                if words[a + p] != dest[at[k] + p]:
                    raise ValueError("graph alias order")


def graph(x, pool):
    # Compact native graph: one slice per exact spelling. Widen if next role needs it.
    offsets = [np.zeros(len(x.parts) + 1, np.int32) for _ in range(2)]
    columns = [np.empty(0, np.int32) for _ in range(2)]
    base = 0
    for role, ids, key in roles(x):
        source = plan.native(role, pool)
        take = key >= base
        require(np.array_equal(key[take], np.arange(base, base + take.sum())), "nonunique native address")
        for i, at in enumerate(offsets):
            off, words = source[i], source[i + 2]
            rows = ids[take]
            size = (off[rows + 1] - off[rows]).sum()
            if not base:
                size += 128 * (len(x.parts) - len(ids))
            if at[base] + size > len(columns[i]):
                columns[i].resize(int(at[base] + size), refcheck=False)
            _copy(ids, key, at, off, words, columns[i], base)
        base += int(take.sum())
        del source
    require(base == len(x.parts), "incomplete native graph")
    return *offsets, *columns


def corrections(x):
    missing = np.flatnonzero(x.use == 2)
    names = []
    for role, ids, _ in roles(x):
        now, smiles, _ = plan.addresses(role)
        require(np.array_equal(now, ids), "axes drift")
        names.append(smiles)
    frame = pl.DataFrame(dict(smiles=pl.concat(names).gather(x.first[missing]), d=missing))
    location = np.full(len(x.parts), -1, np.int32)
    kind = x.use.copy()
    for slot, table, root in historical(frame):
        off = np.load(root / "frag_off.npy", mmap_mode="r")
        ix = table["d"].to_numpy()
        row = table["row"].to_numpy()
        keep = (kind[ix] == 2) & (row >= 0) & (row < len(off) - 1)
        ix, row = ix[keep], row[keep]
        good = (off[row + 1] - off[row]) == x.parts[ix].sum(1)
        location[ix[good]] = row[good]
        kind[ix[good]] = slot
        print(root, "matches", len(ix), "complete", good.sum(), flush=True)
    return kind, location


def historical(frame):
    # No target, query, score or family fields. Use only the historical repair crosswalks.
    hits = pl.read_parquet(
        plan.checked(
            NEAR / "proposal-repairs.parquet",
            "2cc240fdeba029df6dbcee489b188306f38a61fa2fcb29315f1db920b7eac450",
        )
    )
    yield 3, frame.join(hits, on="smiles"), NEAR / "packed"
    off = np.load(QUARTER / "packed/frag_off.npy", mmap_mode="r")
    rows = np.load(QUARTER / "proposal_rows.npy")
    big = (off[rows + 1] - off[rows]) > 8192
    ix = np.load(QUARTER / "proposal_positions.npy")[big]
    wanted = pl.DataFrame(dict(position=ix, row=rows[big]))
    table = (
        pl.scan_parquet(ROSTER, row_index_name="position")
        .select("position", "smiles")
        .join(wanted.lazy(), on="position")
        .join(frame.lazy(), on="smiles")
        .unique("d")
        .collect(engine="streaming")
    )
    yield 4, table, QUARTER / "packed"
    maps = pl.concat(
        [pl.scan_parquet(OLD / k).select("smiles", "row") for k in ("smiles.parquet", "pool.parquet")]
    )
    yield 5, maps.join(frame.lazy(), on="smiles").collect(engine="streaming"), OLD / "packed"


def sources(doc):
    store = plan.mol_cache()
    require(doc["source"]["generation"] == store.generation(), "different fragment generation")
    src = {0: store.columns(), 1: plan.overlay(store)}
    for slot, root in enumerate((NEAR, QUARTER, OLD), 3):
        src[slot] = {
            k: np.load(root / f"packed/{k}.npy", mmap_mode="r") for k in ("frag_lo", "frag_hi", "frag_off")
        }
    cfg = SimpleNamespace(root=store.root, computed=False, max_fragments=8192, raw_cap=131072)
    heavy = heavy_overlay.HeavyOverlay(cfg, store.generation())
    return src, heavy


def partial(x, ids, heavy):
    off = np.zeros(len(ids) + 1, np.int64)
    arrays = [(np.empty(0, np.uint64), np.empty(0, np.uint64))]
    for t, i in enumerate(ids):
        row = int(x.row[i])
        if row < 0:
            continue
        hit = heavy._read(heavy._path(row), row, None, None, None)
        if hit is not None:
            use = hit.frag_cuts == 3
            off[t + 1] = use.sum()
            arrays.append((hit.frag_lo[use], hit.frag_hi[use]))
    return np.concatenate([a for a, b in arrays]), np.concatenate([b for a, b in arrays]), off.cumsum()
