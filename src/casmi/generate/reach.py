"""Training rows for a scorer of generated candidates: the generator's products for every library structure.

The generator is `casmi.generate.products.ranked` (every exchange of the seeds scored by transformation rate
over seed rank before a product is made; the order serving uses under a product budget), with the tables of the
vocabulary test (`data/tmp/reach_20261111/predictions.md`, variant wide_cond_lift): the substituents and rates
counted over the seed universe (natural products and library structures, held-out keys left out), a library
seed given the library's rates, and every rate the excess of its substituent on the owner's seeds (`products.Order`).

The rows are the generator's products for every library structure ("owner"), at the owner's formula, from seeds
chosen as a query's would be if the owner were the truth:

    near   up to 16: the nearest structures of the seed world (natural-product database rows and library
           structures, none held out) whose Tanimoto to the owner is at most `r` (the first of a pool of 64
           that can be cut and are no compound taken before)
    far    up to 8 seed-world structures of the owner's size drawn at random (a draw above `r` is refused):
           most of what a spectrum retrieves is unrelated to the truth (eval C3 analog seeds past rank 5:
           median Tanimoto .15-.23)
    self   the owner itself (its own list: the truth is a seed only when the database holds it)

`r` makes the owner as novel as a natural product published after 2017 is against the earlier ones: the owner's
nearest seed-world neighbour is mapped, quantile to quantile, onto `NOVELTY`, and everything nearer than `r` is
taken out of its world (`deleted`: the database rows of its formula above `r`). A quarter of the owners keep
their world (`r` = 1, "known"): the lists of a truth the database holds.

    python -m casmi.generate.reach seeds   --splits data/splits --out data/decoys/reach/splits
    python -m casmi.generate.reach cuts      --splits data/splits --out data/decoys/reach/splits --workers 16
    python -m casmi.generate.reach graphs    --splits data/splits --out data/decoys/reach/splits --workers 16
    python -m casmi.generate.reach rows      --splits data/splits --out data/decoys/reach/splits --workers 16
    python -m casmi.generate.reach deleted --splits data/splits --out data/decoys/reach/splits
    python -m casmi.generate.reach seal    --splits data/splits --out data/decoys/reach/splits
    reach.serve(pack_path, [Query(...)], workers=4)   # serving: a query's rows, made as an owner's are

Tables of OUT. Rows of one owner are contiguous and by `order`; owners are in build order (`build_order`: the
evaluation's first, then the training owners in a fixed random order).

    owners.parquet   mol_id, key, r, nearest (its nearest seed-world Tanimoto), known, seeds, rows, self_rows,
                     made (the generator wrote the owner's own key after this many rows: with a budget B the
                     truth is a product if made < B; null if not within the rows read), made_smiles (its
                     drawing then, as coupled), short (the main rows stop at the work budget, `products.EXCHANGES`
                     exchanges examined a row the list may hold, not at their number; the self rows have
                     the same budget and no flag), unblocked (a held-out owner: see below), first (the
                     owner's first row in rows.parquet),
                     status (null, "not a structure the store reads", or "not among the first N owners" in tables
                     sealed from a `--limit` build: an owner can have no rows without one)
    seeds.parquet    mol_id, seed (its rank, 0 first: the nearest near seed if there is one, then the others in
                     random order), kind (near | far), key, smiles, sim (Tanimoto to the owner), source
                     (np | library), store_row, lib_mol_id, products (rows it gave)
    rows.parquet     mol_id, order (a budget B is the rows with order < B), key (the metric key, only on a row
                     whose skeleton is the owner's: whether a row is the truth is read there; null elsewhere),
                     skel (digest of the heavy-atom skeleton certificate, `products.skeleton_digest`: every
                     drawing and tautomer of one key shares it, and it parts structures exactly), ident (digest
                     of the identity certificate as drawn: one row per ident a list; two tautomers of one
                     compound are two rows, and a served list merges them by key after ranking), seed, site
                     (the seed's cut the substituent replaced: the row's graph is `products.product_graph` of
                     the seed's `Seed` (graphs/), this site and `sub`, no SMILES needed; `Product.smiles`
                     couples it where one is), depth (its exchange's place among all the seeds'), sub, cores,
                     rate (the exchange's score), db_row (the isomer store row of the formula whose graph is the
                     row's: drawn as the row is or as its metric's canonical tautomer, among the rows of the
                     row's skeleton; the lowest if two; -1 if none), deleted (db_row is above the owner's `r`)
    self.parquet     rows.parquet's columns for the owner as its only seed (seed = -1; its `Seed` is the
                     owner's standardised structure). A list of its own: a compound can be in both (one ident)
    rows_decoy.parquet   the generator's products from the same seeds at formulas that are not the owner's, for
                     the lists of a query whose formula is undecided: mol_id, group (the isomer store's group
                     of the formula), then rows.parquet's columns, `order` per (mol_id, group). db_row is the
                     store row of that formula with the row's graph (as rows.parquet's); deleted says that identity is above the owner's `r`
                     (no row of deleted.parquet, which has the owner's formula only). For every owner whose
                     formula the store has, at the first `DECOY_FORMULAS` of `casmi.e2s.slices.decoy_groups`
                     of it, at most DECOY_ROWS a formula (serving's budget of a query's second and third formulas); few exchanges give an isobaric formula (median 8 rows, a quarter of the formulas
                     none), which is what serving writes for a wrong formula too
    owners_decoy.parquet  mol_id, group, rows, short: every owner and formula tried, also those with no rows
    deleted.parquet  mol_id, row (isomer store identity of the owner's formula), tanimoto, key
    manifest.json    what the rows were made from (`inputs`: the store build, the split, digests, parameters)
                     and the counts: `masks` (products checked and dropped by the masks, training owners
                     only), `store_rows_read`, `claimed_twice`, `owner_cpu_seconds`, `digest_cpu_seconds` (the store
                     rows' digests read, in the workers)
    graphs/          `graphs`: per seed structure its `Seed` (structures.arrow, by `products.smiles_hash`,
                     read by `products.SeedGraphs`)
    skeletons/identities_v1/  `rows`: store rows' identity digests (`database_identities`), each made once ever
                     and kept for later builds of the same store (`_Database`)

While `rows` runs, parts/ holds the owners made so far (`build_rows`): rows_NNNN.parquet (main and self rows
together, told apart by seed < 0), seeds_NNNN.parquet and owners_NNNN.parquet (mol_id and the columns `rows`
makes; r, nearest, known and key are in owners_r.parquet), a part being whole once its owners file exists.
Its wrong-formula rows follow as decoy_rows_NNNN.parquet and decoy_owners_NNNN.parquet (the second marks them
as whole); `seal` wants them for every part.

Held-out structures (`casmi.e2s.data.held_out_keys`) are owners too, for validation: their lists are what
serving would write from their seeds, no product left out but the owner (`unblocked`; their seeds are limited
by `r` and held-out-free as every owner's), and a trainer must not train on them. For every other owner
no row has a held-out key and no row a skeleton the store's masks block (`IsomerStore.blocked_skeletons`: those
of the held-out structures and of every listed evaluation candidate, in a database or not; tautomers share a
skeleton, so this blocks more than their keys would). The check is exact: the store's skeletons are the
products' (`casmi.structure.skeleton`, the definition `SKELETON` the store and its masks record, which
`IsomerStore` checks), so a product's digest is looked up in the masks' set itself; the wrong-formula rows
likewise. No seed of any owner has a held-out key, and no row has
its owner's key.

A list ends at its count or at its work budget, a number of exchanges: a part made again on any machine is the
same. Parts are not made again once whole.

Cost: a product is made as arrays (the seed's kept atoms and the substituent's, one bond) and named by canonical
certificates (`casmi.structure.certify`, ~10 us each), RDKit only for the owner-skeleton rows' keys the owner's
own identity does not name (`_names`) and the few graphs the certificates refuse; a database row's identities (as drawn, as its canonical
tautomer) are computed once ever, for each row a product's skeleton reaches (`read_identities`). Seeds are read
from graphs/, made once.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc  # noqa: F401
from numba import njit, prange
from rdkit import Chem, RDLogger

from casmi.e2s.isomers import (
    COCONUT,
    KEPT,
    LOTUS,
    STORE,
    IsomerStore,
    _save_array,
    split_identity,
)
from casmi.e2s.slices import DECOY_PPM, DECOYS, decoy_groups
from casmi.generate.cuts import couple, standardise
from casmi.generate.exchange import normal
from casmi.generate.products import (
    BUDGET,
    EXCHANGES,
    Generator,
    Products,
    Seed,
    SeedCuts,
    SeedGraphs,
    cuts,
    database_identities,
    encode_structures,
    seed_of,
    seed_of_mol,
    skeleton_digest,
    smiles_hash,
)
from casmi.holdout import STRUCTURES
from casmi.receipt import file_digest
from casmi.structure.certify import certificates
from casmi.usage import Scope, Workers, process

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "data/tmp/reach_20261111/generator"  # `vocab_eval.py`'s tables of wide_cond_lift, frozen (`Generator.load`)
# Nearest pre-2017 natural product (Morgan-2 Tanimoto) of 3,000 natural products first published after 2017, at
# the quantiles 0, .05, ..., 1 (`data/tmp/mmp_20261109/sample.parquet`, group "target").
NOVELTY = (.262, .379, .426, .461, .5, .529, .558, .582, .608, .634, .66, .683, .705, .731, .75, .772, .797, .823,
           .853, .901, 1.)
KNOWN = .25  # share of owners whose world is left whole
NEAR, FAR, POOL = 64, 8, 64  # seeds per owner; near seeds are the first NEAR of POOL that can be cut (v7: all of it)
SIZE = 2  # a far seed's heavy atoms are within this of the owner's (widened until there are 64 to draw from)
ROWS, DECOY_ROWS, SELF_ROWS = BUDGET[0], BUDGET[1], 16  # rows kept: serving's budgets, a smaller one is a prefix (`order`)
VERSION = 7  # of the rows' making (`_owner`, `products.Generator.products`, `build_order`): raise it when one changes what a part holds
DECOY_FORMULAS = 2  # wrong formulas an owner is given rows in: the first of `slices.decoy_groups`' 
SOURCES = ("np", "library")  # of a seed-world structure
PART = 4096  # owners per part file
CUT_PART = 16384  # structures per part file of the cuts
CUT_SCHEMA = {"smiles": pl.String, "key": pl.String, "core": pl.List(pl.String), "sub": pl.List(pl.String),
              "atoms": pl.List(pl.UInt16), "formula": pl.List(pl.String)}
ROW_SCHEMA = {"mol_id": pl.UInt32, "order": pl.UInt16, "key": pl.String, "skel": pl.UInt64, "ident": pl.UInt64, "seed": pl.Int16,
              "site": pl.Int16, "depth": pl.UInt32, "sub": pl.String, "cores": pl.UInt32, "rate": pl.Float32, "db_row": pl.Int64, "deleted": pl.Boolean}
# What a worker makes of a product (`_owner`): the row before its database match, with the group it is of.
PRODUCT_SCHEMA = {**{k: v for k, v in ROW_SCHEMA.items() if k not in ("db_row", "deleted")}, "group": pl.Int32}
OWNER_CHUNK = 16  # owners per worker task
ROW_CHUNK = 256  # store rows per task of `_row_digests`
SEED_SCHEMA = {"mol_id": pl.UInt32, "seed": pl.Int16, "kind": pl.String, "key": pl.String, "smiles": pl.String,
               "sim": pl.Float32, "source": pl.String, "store_row": pl.Int64, "lib_mol_id": pl.Int64,
               "products": pl.UInt16}
DECOY_SCHEMA = {"mol_id": pl.UInt32, "group": pl.Int32, **{k: v for k, v in ROW_SCHEMA.items() if k != "mol_id"}}
DECOY_OWNER_SCHEMA = {"mol_id": pl.UInt32, "group": pl.Int32, "rows": pl.UInt16, "short": pl.Boolean}
OWNER_SCHEMA = {"mol_id": pl.UInt32, "seeds": pl.UInt16, "rows": pl.UInt16, "self_rows": pl.UInt16, "made": pl.UInt16,
                "made_smiles": pl.String, "short": pl.Boolean, "unblocked": pl.Boolean, "status": pl.String}


def held_out_keys(splits: Path) -> np.ndarray:
    """`casmi.e2s.data.held_out_keys`, imported where it is called: that module imports torch (0.9 GB a
    process), which no worker here needs."""
    from casmi.e2s.data import held_out_keys as keys

    return keys(splits)


# --- nearest seeds -------------------------------------------------------------------------------------------

@njit(inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def _bit_counts(fp):
    out = np.zeros(len(fp), np.int64)
    for i in range(len(fp)):
        for w in range(fp.shape[1]):
            out[i] += _popcount(fp[i, w])
    return out


@njit(inline="always")
def _worse(sim_a, at_a, sim_b, at_b):
    """Whether (sim_a, at_a) is ranked after (sim_b, at_b): lower similarity, then the later world index."""
    return sim_a < sim_b or (sim_a == sim_b and at_a > at_b)


@njit(parallel=True, cache=True)
def _nearest(w_fp, w_bits, w_id, a_fp, a_id, a_max, top, sims):
    """Per anchor, the world structures other than itself (`w_id` != `a_id`) with Tanimoto at most `a_max`, the
    `top.shape[1]` nearest in descending order (ties by world index): indices into `top` (-1 past the end) and
    similarities into `sims`. Exact: a structure is skipped only when its bit count bounds it below the list."""
    k, words = top.shape[1], w_fp.shape[1]
    for i in prange(len(a_fp)):
        a = a_fp[i]
        bits = 0
        for w in range(words):
            bits += _popcount(a[w])
        heap_s, heap_j, n = np.empty(k, np.float32), np.empty(k, np.int64), 0  # a min-heap: the worst kept on top
        for j in range(len(w_fp)):
            if w_id[j] == a_id[i]:
                continue
            other = w_bits[j]
            if n == k and min(bits, other) < heap_s[0] * max(bits, other):  # Tanimoto <= min / max
                continue
            inter = 0
            for w in range(words):
                inter += _popcount(a[w] & w_fp[j, w])
            union = bits + other - inter
            s = np.float32(inter / union) if union else np.float32(0.0)
            if s > a_max[i]:
                continue
            if n < k:
                c = n
                n += 1
                while c > 0:  # sift up
                    p = (c - 1) // 2
                    if not _worse(s, j, heap_s[p], heap_j[p]):
                        break
                    heap_s[c], heap_j[c] = heap_s[p], heap_j[p]
                    c = p
                heap_s[c], heap_j[c] = s, j
            elif _worse(heap_s[0], heap_j[0], s, j):
                c = 0
                while True:  # sift down
                    m = 2 * c + 1
                    if m >= k:
                        break
                    if m + 1 < k and _worse(heap_s[m + 1], heap_j[m + 1], heap_s[m], heap_j[m]):
                        m += 1
                    if not _worse(heap_s[m], heap_j[m], s, j):
                        break
                    heap_s[c], heap_j[c] = heap_s[m], heap_j[m]
                    c = m
                heap_s[c], heap_j[c] = s, j
        order = np.argsort(-heap_s[:n].astype(np.float64) + heap_j[:n] * 1e-12)  # sims differ by > 1e-5, j < 1e6
        for c in range(n):
            top[i, c], sims[i, c] = heap_j[order[c]], heap_s[order[c]]


@njit(parallel=True, cache=True)
def _above(fp, group_off, group_rep, a_fp, a_group, a_own, a_max, count, rows, sims, offsets):
    """Per anchor, the identities of its formula group other than its own with Tanimoto above `a_max`: their
    number into `count`, and, given `offsets` (the second pass), the rows and similarities into `rows`, `sims`."""
    words, fill = fp.shape[1], len(offsets) > 0
    for i in prange(len(a_fp)):
        g = a_group[i]
        if g < 0 or a_max[i] >= 1.0:
            continue
        a = a_fp[i]
        bits = 0
        for w in range(words):
            bits += _popcount(a[w])
        n = 0
        for r in range(group_off[g], group_off[g] + group_rep[g]):
            if r == a_own[i]:
                continue
            inter, other = 0, 0
            for w in range(words):
                b = fp[r, w]
                inter += _popcount(a[w] & b)
                other += _popcount(b)
            union = bits + other - inter
            s = np.float32(inter / union) if union else np.float32(0.0)
            if s > a_max[i]:
                if fill:
                    rows[offsets[i] + n], sims[offsets[i] + n] = r, s
                n += 1
        count[i] = n


def _unit(keys: list[str], salt: str) -> np.ndarray:
    """A number in [0, 1) per key, fixed by the key and `salt`."""
    h = [int.from_bytes(hashlib.blake2b(f"{salt}:{k}".encode(), digest_size=8).digest(), "little") for k in keys]
    return np.array(h, np.uint64) / np.float64(2 ** 64)


def seed_world(store: IsomerStore, corpus: pl.DataFrame, held: np.ndarray) -> pl.DataFrame:
    """The structures a seed is drawn from, none held out: every natural-product identity of the store, and
    every library structure the store reads (`KEPT`) that is none of those. `id` names the structure where an
    owner may be it: the store identity, or a code of the library key (below -1)."""
    flagged = np.flatnonzero(store.flags & (COCONUT | LOTUS))
    rows = np.unique(store.ident[flagged]).astype(np.int64)
    rows = rows[~store.held_out[rows]]
    a = store.anchors
    lib = corpus.with_columns(own=pl.Series(a.own.astype(np.int64)), status=pl.Series(a.status), code=-2 - pl.col("key").rank("dense").cast(pl.Int64))
    lib = (lib.filter(pl.col("status") == KEPT, ~pl.col("key").is_in(held.tolist()))
           .with_columns(id=pl.when(pl.col("own") >= 0).then("own").otherwise("code"))
           .filter(~pl.col("id").is_in(rows.tolist())).unique("id", keep="first", maintain_order=True))
    return pl.concat([
        pl.DataFrame({"id": rows, "atoms": store.atoms[rows].astype(np.int64)}).select(
            "id", source=pl.lit("np"), store_row="id", lib_mol_id=pl.lit(-1, pl.Int64), atoms="atoms"),
        lib.select("id", source=pl.lit("library"), store_row=pl.col("own"), lib_mol_id=pl.col("mol_id").cast(pl.Int64),
                   atoms=pl.col("n_heavy").cast(pl.Int64))])


FAR_SIM = "far_sim.npy"  # per owner the Tanimoto of each far seed to it (`_far_sims`)


def _far_sims(store: IsomerStore, world: pl.DataFrame, far: np.ndarray, chunk: int = 1 << 16) -> np.ndarray:
    """Per owner (anchor), the Tanimoto of each of its far seeds (`far`: seed-world indices, -1 past the end) to
    it (float64, as `_pair_tanimoto` makes it, so `sim > r` decides as a fresh sim would; NaN past the end). The
    store's fingerprints are read in row order."""
    a = store.anchors
    at = np.unique(far[far >= 0])
    lib, rows = world["lib_mol_id"].to_numpy()[at], world["store_row"].to_numpy()[at]
    fp = np.zeros((len(at), a.fp.shape[1]), np.uint64)
    fp[lib >= 0] = a.fp[lib[lib >= 0]]
    from_store = np.flatnonzero(lib < 0)
    by_row = from_store[np.argsort(rows[from_store], kind="stable")]
    fp[by_row] = store.fp[rows[by_row]]
    sims = np.full(far.shape, np.nan)
    for lo in range(0, len(far), chunk):
        part = far[lo:lo + chunk]
        owner, slot = np.nonzero(part >= 0)
        sims[lo + owner, slot] = _pair_tanimoto(np.asarray(a.fp[lo + owner], np.uint64), fp[np.searchsorted(at, part[owner, slot])])
    return sims


def _owner_ids(store: IsomerStore, corpus: pl.DataFrame) -> pl.DataFrame:
    """The corpus with what an owner is to the store: its `id` (as `seed_world`'s), group and status."""
    a = store.anchors
    return corpus.with_columns(own=pl.Series(a.own.astype(np.int64)), group=pl.Series(a.group.astype(np.int64)),
                               status=pl.Series(a.status), code=-2 - pl.col("key").rank("dense").cast(pl.Int64)
                               ).with_columns(id=pl.when(pl.col("own") >= 0).then("own").otherwise("code"))


def _log(start: float, message: str) -> None:
    print(f"[{time.time() - start:7.0f} s] {message}", flush=True)


def build_seeds(out: Path, splits: Path, pool: int = POOL) -> None:
    """Stage 1: every owner's `r` and seed pool (`out`/owners_r.parquet, pool.npy, pool_sim.npy, far.npy,
    far_sim.npy, world.parquet)."""
    start = time.time()
    store = IsomerStore(STORE, splits)
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula", "n_heavy"])
    world = seed_world(store, corpus, held_out_keys(splits))
    a = store.anchors
    lib = world["lib_mol_id"].to_numpy()
    w_fp = np.where((lib >= 0)[:, None], a.fp[np.maximum(lib, 0)], store.fp[np.maximum(world["store_row"].to_numpy(), 0)])
    w_fp = np.ascontiguousarray(w_fp, np.uint64)
    w_bits, w_id = _bit_counts(w_fp), world["id"].to_numpy()
    owners = _owner_ids(store, corpus)
    ok = owners["status"].to_numpy() == KEPT
    a_fp, a_id = np.ascontiguousarray(a.fp, np.uint64), np.where(ok, owners["id"].to_numpy(), np.iinfo(np.int64).min)
    _log(start, f"seed world {len(world)} ({int((lib < 0).sum())} database natural products, {int((lib >= 0).sum())} "
                f"library structures); owners {int(ok.sum())} of {len(ok)}")
    top, sims = np.full((len(a_fp), 1), -1, np.int64), np.zeros((len(a_fp), 1), np.float32)
    _nearest(w_fp, w_bits, w_id, a_fp, a_id, np.where(ok, 2.0, -1.0).astype(np.float32), top, sims)
    nearest = sims[:, 0]
    _log(start, f"nearest seed-world structure: quartiles {np.round(np.quantile(nearest[ok], [.25, .5, .75]), 3).tolist()}")
    # Quantile to quantile onto NOVELTY: an owner's rank among the owners by its nearest neighbour.
    rank = np.zeros(len(ok))
    rank[ok] = (np.argsort(np.argsort(nearest[ok], kind="stable"), kind="stable") + .5) / ok.sum()
    r = np.interp(rank, np.linspace(0, 1, len(NOVELTY)), NOVELTY).astype(np.float32)
    known = _unit(owners["key"].to_list(), "known") < KNOWN
    r = np.where(known, np.float32(1.0), r)
    top, sims = np.full((len(a_fp), pool), -1, np.int64), np.full((len(a_fp), pool), np.nan, np.float32)
    _nearest(w_fp, w_bits, w_id, a_fp, a_id, np.where(ok, r, -1.0).astype(np.float32), top, sims)
    _log(start, f"pools: first seed's Tanimoto quartiles {np.round(np.nanquantile(sims[ok, 0], [.25, .5, .75]), 3).tolist()}; "
                f"owners with a full pool {int((top[ok, -1] >= 0).sum())}")
    # Far seeds: uniform over the world structures of the owner's size.
    by_size = np.argsort(world["atoms"].to_numpy(), kind="stable")
    sizes = world["atoms"].to_numpy()[by_size]
    far = np.full((len(a_fp), FAR), -1, np.int64)
    heavy = owners["n_heavy"].to_numpy()
    for i in np.flatnonzero(ok):
        width = SIZE
        while True:
            lo, hi = np.searchsorted(sizes, [heavy[i] - width, heavy[i] + width + 1])
            if hi - lo >= 64 or width > 96:
                break
            width *= 2
        draw = by_size[lo + np.random.default_rng([20261111, i]).choice(hi - lo, min(FAR + 1, hi - lo), replace=False)]
        draw = draw[w_id[draw] != a_id[i]][:FAR]
        far[i, :len(draw)] = draw
    out.mkdir(parents=True, exist_ok=True)
    world.write_parquet(out / "world.parquet")
    np.save(out / "pool.npy", top.astype(np.int32))
    np.save(out / "pool_sim.npy", sims)
    np.save(out / "far.npy", far.astype(np.int32))
    np.save(out / FAR_SIM, _far_sims(store, world, far))
    owners.select("mol_id", "key", r=pl.Series(r), nearest=pl.Series(nearest), known=pl.Series(known),
                  status=pl.when(pl.Series(ok)).then(None).otherwise(pl.lit("not a structure the store reads"))
                  ).write_parquet(out / "owners_r.parquet")
    _log(start, f"saved to {out}")


# --- cuts ----------------------------------------------------------------------------------------------------

def _world_smiles(store: IsomerStore, corpus: pl.DataFrame, world: pl.DataFrame, used: np.ndarray) -> dict[int, str]:
    """The stored SMILES of the seed-world structures `used` (indices into `world`)."""
    lib, rows = world["lib_mol_id"].to_numpy()[used], world["store_row"].to_numpy()[used]
    smiles = dict(zip(used[lib >= 0].tolist(), corpus["smiles"].gather(lib[lib >= 0]).to_list(), strict=True))
    smiles.update(zip(used[lib < 0].tolist(), store.smiles(rows[lib < 0]), strict=True))
    return smiles


def _used(near: np.ndarray, far: np.ndarray) -> np.ndarray:
    """The seed-world structures that owners with these pool rows can take as seeds, but for the few whose first
    seeds are refused (no cuts, a key met before): those are cut when met."""
    used = np.unique(np.concatenate([near[:, :NEAR + 2].ravel(), far.ravel()]))
    return used[used >= 0]


def _cut(smiles: str) -> tuple:
    key, made = cuts(smiles)
    return (smiles, key, *(list(column) for column in (zip(*made, strict=True) if made else ((), (), (), ()))))


def _quiet() -> None:
    RDLogger.DisableLog("rdApp.*")


def _cut_parts(out: Path) -> list[Path]:
    return sorted((out / "cuts").glob("cuts_*.parquet"))


def _cut_structures(out: Path) -> set[str]:
    """The structures the cuts parts hold."""
    paths = _cut_parts(out)
    return set(pl.read_parquet(paths, columns=["smiles"])["smiles"].to_list()) if paths else set()


def _add_cut_part(out: Path, table: pl.DataFrame) -> Path:
    """`table` (`CUT_SCHEMA`) as the next cuts part, written whole, then named; `count` says how many there are."""
    parts = out / "cuts"
    parts.mkdir(parents=True, exist_ok=True)
    path = parts / f"cuts_{len(_cut_parts(out)):04d}.parquet"
    table.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    (parts / "count").write_text(str(len(_cut_parts(out))))  # `graphs` checks that the parts are all there
    return path


def build_cuts(out: Path, splits: Path, workers: int) -> None:
    """Stage 2: `products.cuts` of every owner and of every structure an owner's first seeds can be, by its
    stored SMILES (`out`/cuts/). Each structure is cut once ever: a rerun (a stopped one, or one after the
    seeds asked for more structures) cuts those no part holds, into parts after the last."""
    start = time.time()
    store = IsomerStore(STORE, splits)
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"])
    ok = pl.read_parquet(out / "owners_r.parquet")["status"].is_null().to_numpy()
    used = _used(np.load(out / "pool.npy")[ok], np.load(out / "far.npy")[ok])
    world = _world_smiles(store, corpus, pl.read_parquet(out / "world.parquet"), used)
    wanted = {*world.values(), *corpus["smiles"].filter(pl.Series(ok)).to_list()}
    todo = sorted(wanted - _cut_structures(out))
    _log(start, f"{len(wanted)} structures ({len(used)} seeds, {int(ok.sum())} owners), {len(todo)} not cut yet")
    # An executor, not `multiprocessing.Pool`: a worker the kernel kills ends the stage (a rerun resumes it)
    # where a pool would wait for its result for ever.
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _quiet) as pool:
        for lo in range(0, len(todo), CUT_PART):
            table = list(pool.map(_cut, todo[lo:lo + CUT_PART], chunksize=32))
            path = _add_cut_part(out, pl.DataFrame(table, schema=CUT_SCHEMA, orient="row"))
            _log(start, f"{path.name}: {lo + len(table)} of {len(todo)}")


def _cuts_of(out: Path, smiles: list[str]) -> dict[str, tuple[str | None, SeedCuts]]:
    """The cuts `build_cuts` made of these structures."""
    table = pl.scan_parquet(out / "cuts/cuts_*.parquet").filter(pl.col("smiles").is_in(smiles)).collect()
    return {s: (key, tuple(zip(core, sub, atoms, formula, strict=True))) for s, key, core, sub, atoms, formula in table.iter_rows()}


# --- seed graphs -------------------------------------------------------------------------------------------

GRAPHS = "graphs"  # `out`/graphs/: structures.arrow, manifest.json (`build_graphs`)
GRAPH_SCHEMA = pa.schema([("hash", pa.uint64()), ("smiles", pa.string()), ("key", pa.string()), ("std", pa.string()),
                          ("label", pa.list_(pa.int32())), ("ends", pa.list_(pa.int16())), ("bond", pa.list_(pa.int8())),
                          ("core", pa.list_(pa.string())), ("sub", pa.list_(pa.string())), ("atoms", pa.list_(pa.uint16())),
                          ("formula", pa.list_(pa.string())), ("attach", pa.list_(pa.int16())), ("lost", pa.list_(pa.int16()))])
GRAPH_CHUNK = 1024  # structures per task


def _graph_row(cut: tuple) -> tuple:
    """A structure's row of structures.arrow from its row of the cuts (`build_cuts`): its `products.Seed` made
    from the standardised structure the cuts were made from, rebuilt by putting its first cut's substituent back
    on its core (7 ms, where standardising again is 26), and the cuts that seed makes checked against the
    stored ones; from the SMILES (`products.seed_of`, as serving makes it) where they differ or there is no cut.
    The last field: 0 rebuilt, 1 made from the SMILES, 2 rejected (no seed: `cuts.standardise` refuses it). The
    cuts are compared as (core, substituent) pairs: a core's heavy atoms and formula are its string's, so `cut`
    may hold just (smiles, key, core, sub), as `extend_graphs`' cuts made elsewhere do."""
    smiles, key, core, sub = cut[:4]
    stored = sorted(zip(core, sub, strict=True))
    seed, how = None, 1
    if key is not None and core:
        std = couple(core[0], (sub[0],))
        mol = Chem.MolFromSmiles(std) if std is not None else None
        seed = seed_of_mol(key, mol) if mol is not None else None
        if seed is not None and _pairs(seed) == stored:
            how = 0
        else:
            seed = None
    if seed is None:
        std = standardise(smiles)
        seed = seed_of(smiles)
        if seed is None:
            return (smiles_hash(smiles), smiles, None, None, *([],) * 9, 2)
        if seed.key != key or _pairs(seed) != stored:
            raise ValueError(f"{smiles}: its cuts are not the stored cuts")
        std = std[0]
    core, sub, n_core, formula = (list(c) for c in zip(*seed.cuts, strict=True)) if seed.cuts else ([],) * 4
    return (smiles_hash(smiles), smiles, seed.key, std, seed.label.astype(np.int32).tolist(), seed.ends.ravel().tolist(),
            seed.bond.tolist(), core, sub, n_core, formula, seed.attach.tolist(), seed.lost.tolist(), how)


def _pairs(seed: Seed) -> list[tuple[str, str]]:
    return sorted((core, sub) for core, sub, *_ in seed.cuts)


def graph_batch(cuts: Iterable[tuple]) -> tuple[pa.RecordBatch, np.ndarray]:
    """structures.arrow's rows of structures given as rows of the cuts (smiles, key, core, sub, atoms, formula),
    and how many were rebuilt, made from the SMILES and rejected (`_graph_row`)."""
    made = [_graph_row(c) for c in cuts]
    columns = list(zip(*(m[:-1] for m in made), strict=True)) or [[]] * len(GRAPH_SCHEMA)
    return (pa.record_batch([pa.array(c, type=f.type) for c, f in zip(columns, GRAPH_SCHEMA, strict=True)], schema=GRAPH_SCHEMA),
            np.bincount([m[-1] for m in made], minlength=3))


def _graph_rows(task: tuple[Path, int, int]) -> tuple[pa.RecordBatch, np.ndarray]:
    """`graph_batch` of `n` structures of a cuts part from its row `lo`."""
    path, lo, n = task
    return graph_batch(pl.read_parquet(path, columns=["smiles", "key", "core", "sub", "atoms", "formula"]).slice(lo, n).rows())


def write_structures(directory: Path, batches: list[pa.RecordBatch]) -> int:
    """structures.arrow in `directory` from `graph_batch`es (sorted by hash, one batch, the cuts' strings
    dictionary-encoded: `products.encode_structures`); its row count."""
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_batches(batches, GRAPH_SCHEMA).sort_by("hash").combine_chunks()
    if (np.diff(table["hash"].to_numpy().astype(np.uint64)) == 0).any():
        raise ValueError("two stored SMILES share a hash")
    table = encode_structures(table)
    with pa.OSFile(str(directory / "structures.tmp"), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)  # one batch: a reader maps it without copying
    (directory / "structures.tmp").rename(directory / "structures.arrow")
    return table.num_rows


def seed_graphs(directory: Path, smiles: Iterable[str]) -> int:
    """structures.arrow of the given structures (each once), made here from their SMILES: what `graphs` makes of
    the cuts, for a set of seeds of one's own (a serving release's, a test's)."""
    rows = []
    for s in dict.fromkeys(smiles):
        key, made = cuts(s)
        rows.append((s, key, *([list(c) for c in zip(*made, strict=True)] if made else ([],) * 4)))
    return write_structures(directory, [graph_batch(rows)[0]])


def build_graphs(out: Path, workers: int) -> None:
    """Stage 2c: the seeds' graphs (`out`/graphs/), what `rows` makes products from and a reader composes a
    product's graph from (`products.product_graph`).

    structures.arrow  per structure of the cuts (`build_cuts`), by `smiles_hash` ascending (Arrow IPC, read
                      memory-mapped): hash, smiles (as stored), key (null: rejected), std (the standardised
                      structure the seed is, as `cuts.standardise` writes it; parsed by RDKit its atoms are
                      label's order), label (`certify.atom_label` per atom: element, charge, total H, radical,
                      isotope), ends (bonds as atom pairs, flat), bond (single 1, double 2, triple 3, aromatic
                      4, other 5), the cuts (core, sub, atoms, formula: `products.SeedCuts`) and per cut the core
                      atom the substituent was on (attach) and its first atom (lost; -1 a hydrogen); core, sub
                      and formula are dictionary-encoded, each dictionary sorted (`products.encode_structures`:
                      a core's index is its rank among the cores, which `products.SeedGraphs` codes cuts by)

    The vocabulary's substituent graphs are the generator's (`products.write_substituents`)."""
    start = time.time()
    directory = out / GRAPHS
    directory.mkdir(parents=True, exist_ok=True)
    paths = _cut_parts(out)
    if len(paths) != int((out / "cuts/count").read_text()):
        raise ValueError("the cuts are not all made: run `cuts` to the end")
    tasks = [(p, lo, GRAPH_CHUNK) for p in paths for lo in range(0, pl.scan_parquet(p).select(pl.len()).collect().item(), GRAPH_CHUNK)]
    _log(start, f"{len(paths)} cuts parts, {len(tasks)} tasks")
    batches, how = [], np.zeros(3, np.int64)
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _quiet) as pool:
        for n, (batch, counts) in enumerate(pool.map(_graph_rows, tasks)):
            batches.append(batch)
            how += counts
            if n % 50 == 0:
                _log(start, f"{int(how.sum())} structures made")
    rows = write_structures(directory, batches)
    del batches
    manifest = {"structures": rows, "rebuilt": int(how[0]), "from_smiles": int(how[1]), "rejected": int(how[2]), "cuts": sorted((p.name, p.stat().st_size) for p in (out / "cuts").glob("cuts_*.parquet"))}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
    _log(start, f"saved: {json.dumps({k: v for k, v in manifest.items() if k != 'cuts'})}")


def _read_structures(directory: Path) -> pa.Table:
    """structures.arrow, its cut columns decoded to strings (`GRAPH_SCHEMA`): what `write_structures` takes."""
    table = pa.ipc.open_file(pa.memory_map(str(directory / "structures.arrow"))).read_all()  # mapped while the table lives
    return table.cast(GRAPH_SCHEMA)


def extend_graphs(out: Path, precut: Path, workers: int) -> None:
    """Stage 2d: structures cut elsewhere, added to the cuts and to structures.arrow. `precut`: a parquet of
    (smiles, key, core, sub) as `products.cuts` gives them (a uniform sample checked equal to it first). Each
    is rebuilt from its first cut as `graphs` rebuilds a cut structure (`_graph_row`: its cuts must be the
    precut's, else it is made from the SMILES and must agree), so it is not standardised again; its row joins
    structures.arrow and its cuts (the seed's, with heavy atoms and formulas) a new cuts part. Structures the
    cuts hold already are left. manifest.json lists each extension (file digest, counts)."""
    start = time.time()
    directory = out / GRAPHS
    table = pl.read_parquet(precut, columns=["smiles", "key", "core", "sub"]).unique("smiles", keep="first", maintain_order=True)
    table = table.filter(~pl.col("smiles").is_in(list(_cut_structures(out))))
    rows = table.rows()
    _log(start, f"{len(rows)} structures of {precut} to add")
    if not rows:
        return
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _quiet) as pool:
        made = list(pool.map(graph_batch, [rows[i:i + GRAPH_CHUNK] for i in range(0, len(rows), GRAPH_CHUNK)]))
    batches, how = [b for b, _ in made], sum(h for _, h in made)
    _log(start, f"rebuilt {int(how[0])}, made from the SMILES {int(how[1])}, rejected {int(how[2])}")
    added = pa.Table.from_batches(batches, GRAPH_SCHEMA)
    part = _add_cut_part(out, pl.from_arrow(added.select(["smiles", "key", "core", "sub", "atoms", "formula"])).cast(CUT_SCHEMA))
    n = write_structures(directory, [*_read_structures(directory).to_batches(), *batches])
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["structures"] = n
    manifest["cuts"] = sorted((p.name, p.stat().st_size) for p in _cut_parts(out))
    manifest.setdefault("extended", []).append({"precut": str(precut), "sha256": file_digest(precut)["sha256"], "part": part.name,
                                                "structures": len(rows), "rebuilt": int(how[0]), "from_smiles": int(how[1]), "rejected": int(how[2])})
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
    _log(start, f"saved: structures.arrow holds {n} structures")


# --- skeletons ---------------------------------------------------------------------------------------------

SKELETONS = "skeletons"  # `out`/skeletons/: the store rows' identities (`IDENTITIES`); skeletons are the store's own


# --- rows ----------------------------------------------------------------------------------------------------

_G: dict = {}


def _pair_tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto of row i of `a` to row i of `b`."""
    inter = np.bitwise_count(a & b).sum(1, dtype=np.int64)
    union = np.bitwise_count(a).sum(1, dtype=np.int64) + np.bitwise_count(b).sum(1, dtype=np.int64) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _seed(structure: str) -> Seed | None:
    """A structure's `Seed`: from structures.arrow (`build_graphs`), made from the SMILES if it is not there."""
    graphs = _G["graphs"]
    at = graphs.find(structure)
    if at >= 0:
        return graphs.seed(at)
    _G["counts"]["seeds_made"] += 1
    return seed_of(structure)


def _world_seed(at: int) -> tuple[Seed | None, str]:
    """Seed-world structure `at`'s `Seed` and stored SMILES, from its structures.arrow row (`_world_graphs`); made
    from the SMILES if it is not there (a seed past those `build_cuts` cut, met when the first are refused)."""
    graphs, row = _G["graphs"], int(_G["w_graph"][at])
    if row >= 0:
        return graphs.seed(row), graphs.smiles(row)
    lib = int(_G["w_lib"][at])
    smiles = _G["smiles"][lib] if lib >= 0 else _G["store"].smiles([int(_G["w_row"][at])])[0]
    _G["counts"]["seeds_made"] += 1
    return seed_of(smiles), smiles


def _world_graphs(store: IsomerStore, corpus: pl.Series, world: pl.DataFrame, graphs: SeedGraphs) -> np.ndarray:
    """Per seed-world structure its structures.arrow row by its stored SMILES (-1: not there)."""
    lib, rows = world["lib_mol_id"].to_numpy(), world["store_row"].to_numpy()
    hashes = np.zeros(len(world), np.uint64)
    hashes[lib >= 0] = [smiles_hash(x) for x in corpus.gather(lib[lib >= 0]).to_list()]
    hashes[lib < 0] = [smiles_hash(x) for x in store.smiles(rows[lib < 0])]
    return graphs.find_hashes(hashes).astype(np.int32)


def _names(seed: Seed | None) -> dict[int, str]:
    """Identity digests whose metric key is known without computing it (`Generator.products`' `named`): the
    owner's seed's, the metric's canonical tautomer stereo-free (`cuts.standardise`), whose key is the seed's. A
    product with that identity is that graph, so its key is that key: two fifths of the owner-skeleton products
    (the first 300 owners of part 0: 264 of 674, none named a key other than `metric_key`'s; the owner as
    drawn and RDKit's tautomer of it name 5 more)."""
    if seed is None:
        return {}
    cert, ident, _, _ = certificates(seed.label, seed.element, seed.ends, seed.bond)
    return {int(ident): seed.key} if len(cert) else {}


def _frame(lists: list[tuple[int, int, bool, Products]], subs: pl.Series) -> pl.DataFrame:
    """`PRODUCT_SCHEMA` rows of lists (owner, group, a self list: seed -1, its products), in the lists' order."""
    sizes = np.array([len(p) for *_, p in lists], np.int64)
    first = np.cumsum(sizes) - sizes
    key: list[str | None] = [None] * int(sizes.sum())
    for start, (*_, p) in zip(first.tolist(), lists, strict=True):
        for i, k in p.keys.items():
            key[start + i] = k

    def column(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for *_, p in lists]) if lists else np.zeros(0, np.int64)

    return pl.DataFrame({
        "mol_id": np.repeat([m for m, *_ in lists], sizes), "order": np.arange(int(sizes.sum())) - np.repeat(first, sizes),
        "key": pl.Series(key, dtype=pl.String), "skel": column("skel"), "ident": column("ident"),
        "seed": np.where(np.repeat([own for _, _, own, _ in lists], sizes), -1, column("seed")), "site": column("site"),
        "depth": column("depth"), "sub": subs.gather(column("sub")), "cores": column("cores"), "rate": column("rate"),
        "group": np.repeat([g for _, g, *_ in lists], sizes)}).cast(PRODUCT_SCHEMA)


def _owner(mol: int) -> tuple[list, list[tuple], tuple, list, list[tuple], int]:
    """One owner's lists (main and self: `_frame`'s; db_row and deleted to come: `_resolve`), seeds, summary, its
    wrong-formula lists and their summary per formula, and its skeleton digest."""
    store, generator, held = (_G[k] for k in ("store", "generator", "held"))
    key, smiles, formula = _G["keys"][mol], _G["smiles"][mol], _G["formulas"][mol]
    r, group = float(_G["r"][mol]), int(store.anchors.group[mol])
    # A held-out owner is never trained on: its lists are what serving would write for it, nothing left out.
    # The masks keep evaluation candidates out of the lists of the owners that are: a product with a blocked
    # skeleton is left out whatever its key (exact: every drawing and tautomer of one key shares its skeleton
    # digest, and the blocked set is the masks' own, of the same definition), and one of the owner's skeleton
    # with a held-out key. The owner is met before them: it
    # can be an evaluation query's listed candidate.
    unblocked = key in held
    masks = {} if unblocked else {"skip": held, "blocked": _G["blocked"]}
    # A product is compared by key with the owner alone: only those of its skeleton are keyed.
    own_skel = skeleton_digest(smiles)
    own_seed = _seed(smiles)
    named = _names(own_seed)
    near, far = ([(at, sim) for at, sim in zip(_G[name][mol].tolist(), _G[f"{name}_sim"][mol].tolist(), strict=True) if at >= 0]
                 for name in ("pool", "far"))
    seeds, taken = [], {key}  # (kind, world index, Seed, SMILES, sim): the first of each pool that can be seeds
    for kind, pool, want in (("near", near, NEAR), ("far", far, FAR)):
        stop = len(seeds) + want
        for at, sim in pool:
            if len(seeds) == stop:
                break
            if kind == "far" and sim > r:  # a draw can land inside what the owner's world has lost
                continue
            seed, seed_smiles = _world_seed(at)
            if seed is not None and seed.key not in taken and seed.key not in held:
                taken.add(seed.key)
                seeds.append((kind, at, seed, seed_smiles, sim))
    # A spectrum's list has a related seed or two near the top and mostly unrelated ones after (eval C3: the
    # truth's seed is rank 0 for .37-.55 of the truths made, rank 6 or later for a quarter): the nearest stays
    # first, the others take the following ranks in a random order.
    rest = np.random.default_rng(mol).permutation(np.arange(1, len(seeds))).tolist()
    seeds = [seeds[i] for i in [0, *rest][:len(seeds)]]
    source, store_row, lib_mol_id = _G["world"]
    coded = generator.seeds([s[2] for s in seeds], [_library(bool(source[at]), int(store_row[at])) for _, at, _, _, _ in seeds])
    main = generator.products(coded, normal(formula), ROWS, known=(own_skel,), named=named, truth=key, **masks)
    lists = [(mol, group, False, main)]
    # The owner as a database row (no flag), alone: a one-seed list's shares are 1 for all it carries, so these
    # are ordered by the rates alone (`_G["self"]`: no excess term). A list of its own, with its own budget.
    if own_seed is not None and own_seed.key == key:
        lists.append((mol, group, True, _G["self"].products([own_seed], normal(formula), SELF_ROWS, known=(own_skel,), named=named, truth=key, **masks)))
    given = np.bincount(main.seed, minlength=len(seeds))
    seed_rows = [(mol, n, kind, seed.key, seed_smiles, sim, SOURCES[source[at]], int(store_row[at]), int(lib_mol_id[at]), int(given[n]))
                 for n, (kind, at, seed, seed_smiles, sim) in enumerate(seeds)]
    summary = (mol, len(seeds), len(main), len(lists[1][3]) if len(lists) > 1 else 0, main.made, main.drawing, main.short, unblocked, None)
    # The same seeds at the formulas a list holds beside the owner's (`slices.decoy_groups`), under the same
    # rules; no product there shares the owner's skeleton (another formula has other heavy atoms).
    wrong, per = [], []
    if group >= 0:
        for other in [g for g in decoy_groups(store, np.array([group]), DECOYS, DECOY_PPM)[0].tolist() if g >= 0][:DECOY_FORMULAS]:
            made = generator.products(coded, normal(store.formula(other)), DECOY_ROWS, **masks)
            wrong.append((mol, other, False, made))
            per.append((mol, other, len(made), made.short))
    return lists, seed_rows, summary, wrong, per, own_skel


def _library(from_library: bool, store_row: int) -> bool:
    """Whether a seed is given the library's rates: a library structure, also one the world has as a natural
    product (a COCONUT or LOTUS identity). Serving's definition is the same (`seeds_of`): every analog, and
    every database row the library holds."""
    rows = _G["library_rows"]
    return from_library or (store_row >= 0 and bool(rows[min(np.searchsorted(rows, store_row), len(rows) - 1)] == store_row))


COUNTS = ("checked", "dropped", "examined", "rdkit")  # summed over every list (`products.Products`)


def _owners(mols: list[int]) -> tuple[dict[str, pl.DataFrame], dict[str, float], dict]:
    """`_owner` of each of `mols`, as frames (`PRODUCT_SCHEMA` for rows and wrong-formula rows; own: each
    owner's skeleton digest), and what they cost: CPU seconds, the lists' counts (`COUNTS`), seeds not in
    structures.arrow; and the worker's `casmi.usage.process()`."""
    start = time.process_time()
    _G["counts"] = {"seeds_made": 0}
    out: dict[str, list] = {"rows": [], "seeds": [], "owners": [], "wrong": [], "wrong_owners": [], "own": []}
    for mol in mols:
        for name, made in zip(out, _owner(mol), strict=True):
            out[name] += [made] if name in ("owners", "own") else made
    counts = _G["counts"] | {name: sum(getattr(p, name) for *_, p in out["rows"] + out["wrong"]) for name in COUNTS}
    frames = {"rows": _frame(out["rows"], _G["subs"]), "wrong": _frame(out["wrong"], _G["subs"])} | {
        name: pl.DataFrame(out[name], schema=schema, orient="row")
        for name, schema in (("seeds", SEED_SCHEMA), ("owners", OWNER_SCHEMA), ("wrong_owners", DECOY_OWNER_SCHEMA))}
    frames["own"] = pl.DataFrame({"mol_id": np.array(mols, np.uint32), "own_skel": np.array(out["own"], np.uint64)})
    return frames, counts | {"seconds": time.process_time() - start}, process()


def _init(splits: Path, out: Path, held: list[str], w_graph: np.ndarray) -> None:
    RDLogger.DisableLog("rdApp.*")
    world = pl.read_parquet(out / "world.parquet", columns=["source", "store_row", "lib_mol_id"])
    if not world["source"].is_in(SOURCES).all():
        raise ValueError("a seed-world source this module does not write")
    store = IsomerStore(STORE, splits)
    generator = Generator.load(TABLES)
    corpus = pl.read_parquet(STRUCTURES, columns=["key", "smiles", "formula"])
    _G.update(store=store, generator=generator, self=dataclasses.replace(generator, order=dataclasses.replace(generator.order, prior=None)),
              subs=pl.Series(generator.tables.subs, dtype=pl.String), held=frozenset(held), blocked=store.blocked_skeletons(),
              library_rows=np.unique(store.anchors.own[(store.anchors.status == KEPT) & (store.anchors.own >= 0)]).astype(np.int64),
              world=((world["source"] == SOURCES[1]).to_numpy().astype(np.int8), world["store_row"].to_numpy(), world["lib_mol_id"].to_numpy()),
              w_lib=world["lib_mol_id"].to_numpy(), w_row=world["store_row"].to_numpy(), w_graph=w_graph, graphs=SeedGraphs(out / GRAPHS),
              keys=corpus["key"].to_list(), smiles=corpus["smiles"].to_list(), formulas=corpus["formula"].to_list(),
              r=pl.read_parquet(out / "owners_r.parquet", columns=["r"])["r"].to_numpy(),
              **{name: np.load(out / f"{name}.npy", mmap_mode="r") for name in ("pool", "pool_sim", "far", "far_sim")})


def _row_digests(rows: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """Per store row, `products.database_identities`: a product is that row's compound when its identity digest
    is either (`_resolve`); the CPU seconds they took, and the worker's `casmi.usage.process()`."""
    start = time.process_time()
    made = np.array([database_identities(s) for s in _G["store"].smiles(rows)], np.uint64).reshape(-1, 2)
    return made, time.process_time() - start, process()


@njit(cache=True)
def _sort_groups(db: np.ndarray, off: np.ndarray, groups: np.ndarray, perm: np.ndarray) -> None:
    """perm[lo:hi] = the rows of each group in `groups` by skeleton digest."""
    for g in groups:
        lo, hi = off[g], off[g + 1]
        perm[lo:hi] = lo + np.argsort(db[lo:hi], kind="mergesort")


@njit(cache=True)
def _matches(group: np.ndarray, skel: np.ndarray, off: np.ndarray, perm: np.ndarray, digest: np.ndarray,
             at: np.ndarray, rows: np.ndarray) -> int:
    """Each product's store rows of its group with its skeleton digest: (product, row) pairs into `at`, `rows`
    (counted only where these are too small); returns the number of pairs."""
    k = 0
    for i in range(len(group)):
        g = group[i]
        if g < 0:
            continue
        lo, hi = off[g], off[g + 1]
        a, b = lo, hi
        while a < b:  # the first place in the group whose digest is not below skel[i]
            mid = (a + b) // 2
            if digest[perm[mid]] < skel[i]:
                a = mid + 1
            else:
                b = mid
        while a < hi and digest[perm[a]] == skel[i]:
            if k < len(at):
                at[k], rows[k] = i, perm[a]
            k += 1
            a += 1
    return k


def _touched(store: IsomerStore, out: Path, splits: Path) -> np.ndarray:
    """The store groups the rows compare products with: the owners' formulas and their wrong formulas."""
    group = store.anchors.group[build_order(out, splits)]
    group = group[group >= 0]
    wrong = decoy_groups(store, group, DECOYS, DECOY_PPM)
    wrong = [g for row in wrong.tolist() for g in [x for x in row if x >= 0][:DECOY_FORMULAS]]
    return np.unique(np.r_[group, np.array(wrong, np.int64)]).astype(np.int64)


IDENTITIES = "identities_v1"  # `out`/skeletons/identities_v1/*.parquet: store rows' `database_identities`


IDENTITY_SCHEMA = {"row": pl.Int64, "drawn": pl.UInt64, "canonical": pl.UInt64}


def read_identities(path: Path, build: str) -> pl.DataFrame:
    """The tautomer-digest store at `path` (`out`/skeletons/IDENTITIES): per database row it holds,
    `products.database_identities` (drawn, canonical tautomer), `IDENTITY_SCHEMA`. Made lazily, once ever a row:
    by the rows builds, for the rows their products' skeletons reach (`_Database`), and read by them and by
    serving (`ServedRows`). Its manifest.json names the store build it holds rows of; rows without it, or of
    another build, are refused."""
    files = sorted(path.glob("*.parquet"))
    manifest = path / "manifest.json"
    stamp = json.loads(manifest.read_text()) if manifest.exists() else None
    if (files or stamp is not None) and stamp != {"build": build}:
        raise ValueError(f"{path} holds rows of {'an unnamed' if stamp is None else 'another'} store build: move it away")
    return pl.read_parquet(files, schema=IDENTITY_SCHEMA) if files else pl.DataFrame(schema=IDENTITY_SCHEMA)


class _Database:
    """The store rows a product may be: those of its formula with its skeleton digest (the store's `skel`, rows
    by digest within each group), and per row read its identity digests (`_row_digests`): each row's once ever,
    kept in skeletons/IDENTITIES (with manifest.json naming the store build they are rows of; the directory's
    name holds `database_identities`' definition) and read back by every later build of that store."""

    def __init__(self, store: IsomerStore, out: Path, groups: np.ndarray):
        self.store = store
        self.digest = store.skel
        self.off = store.group_off.astype(np.int64)
        self.perm = np.zeros(len(store), np.int32)
        _sort_groups(self.digest, self.off, groups.astype(np.int64), self.perm)
        self.saved = out / SKELETONS / IDENTITIES
        table = read_identities(self.saved, store.meta["build"])
        self.known: dict[int, tuple[int, int]] = dict(
            zip(table["row"].to_list(), zip(table["drawn"].to_list(), table["canonical"].to_list(), strict=True), strict=True))
        self.saved.mkdir(parents=True, exist_ok=True)
        (self.saved / "manifest.json").write_text(json.dumps({"build": store.meta["build"]}))

    def pairs(self, group: np.ndarray, skel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        args = (np.asarray(group, np.int64), np.asarray(skel, np.uint64), self.off, self.perm, self.digest)
        n = _matches(*args, np.zeros(0, np.int64), np.zeros(0, np.int64))
        at, rows = np.zeros(n, np.int64), np.zeros(n, np.int64)
        _matches(*args, at, rows)
        return at, rows

    def missing(self, rows: np.ndarray) -> np.ndarray:
        rows = np.unique(rows)
        return rows[[r not in self.known for r in rows.tolist()]] if len(rows) else rows

    def learn(self, rows: np.ndarray, made: np.ndarray) -> None:
        self.known.update(zip(rows.tolist(), map(tuple, made.tolist()), strict=True))

    def keep(self, rows: np.ndarray, made: np.ndarray, name: str) -> None:
        """Saves rows learnt (`learn`) for later builds, as one file `name` (written whole, then named)."""
        if len(rows):
            tmp = self.saved / f"{name}.tmp"
            pl.DataFrame({"row": rows.astype(np.int64), "drawn": made[:, 0], "canonical": made[:, 1]}).write_parquet(tmp)
            tmp.rename(self.saved / f"{name}.parquet")

    def resolve(self, frame: pl.DataFrame, mols: np.ndarray, r: np.ndarray) -> tuple[pl.DataFrame, int]:
        """`frame` (`PRODUCT_SCHEMA`) with db_row (the store identity whose row, as drawn or as its canonical
        tautomer, is the product's identity; -1: none) and deleted (that identity above the owner's `r`), and the
        number of products two identities claim (the lower is taken)."""
        ident = frame["ident"].to_numpy()
        at, rows = self.pairs(frame["group"].to_numpy(), frame["skel"].to_numpy())
        both = np.array([self.known[x] for x in rows.tolist()], np.uint64).reshape(-1, 2)
        hit = (both[:, 0] == ident[at]) | (both[:, 1] == ident[at])
        at, found = at[hit], np.asarray(self.store.ident)[rows[hit]].astype(np.int64)
        db = np.full(frame.height, np.iinfo(np.int64).max, np.int64)
        np.minimum.at(db, at, found)
        top = np.full(frame.height, -1, np.int64)
        np.maximum.at(top, at, found)
        db[db == np.iinfo(np.int64).max] = -1
        there = db >= 0
        mol = frame["mol_id"].to_numpy().astype(np.int64)
        deleted = np.zeros(frame.height, bool)
        deleted[there] = _pair_tanimoto(np.asarray(self.store.anchors.fp[mol[there]]).astype(np.uint64),
                                        np.asarray(self.store.fp[db[there]])) > r[mol[there]]
        return frame.with_columns(db_row=pl.Series(db), deleted=pl.Series(deleted)), int((there & (top != db)).sum())


def _inputs(store: IsomerStore, splits: Path, out: Path) -> dict:
    """What the rows are made from: parts made from anything else are not parts of this table."""
    return {"build": store.meta["build"], "splits": split_identity(splits), "structures": file_digest(STRUCTURES),
            "tables": {p.name: file_digest(p) for p in sorted(TABLES.glob("*.parquet"))}, "novelty": NOVELTY,
            "masks": file_digest(store.exclusions), "blocked_skeletons": file_digest(store.exclusions.with_name("skels.npy")),
            "seeds": {name: file_digest(out / name) for name in ("owners_r.parquet", "world.parquet", "pool.npy", "pool_sim.npy", "far.npy", FAR_SIM)},
            "cuts": sorted((p.name, p.stat().st_size) for p in (out / "cuts").glob("cuts_*.parquet")),
            "graphs": file_digest(out / GRAPHS / "structures.arrow"), "skeleton": store.skeleton_definition,
            "version": VERSION,
            "parameters": {"known": KNOWN, "near": NEAR, "far": FAR, "pool": POOL, "size": SIZE, "rows": ROWS, "decoy_rows": DECOY_ROWS, "self_rows": SELF_ROWS,
                           "exchanges": EXCHANGES, "part": PART, "decoys": {"formulas": DECOY_FORMULAS, "of": DECOYS, "ppm": DECOY_PPM}}}


def build_order(out: Path, splits: Path) -> np.ndarray:
    """The owners in the order their rows are made: those an evaluation reads first (the truths of the split's
    queries, then the other structures held out of training), then the rest; each group in an order fixed by
    the keys. Every prefix of the last group is so a uniform sample of the training owners."""
    owners = pl.read_parquet(out / "owners_r.parquet")
    mols = np.flatnonzero(owners["status"].is_null().to_numpy())
    queries = pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"]
    keys = owners["key"].gather(mols)
    group = np.where(keys.is_in(queries.to_list()).to_numpy(), 0, np.where(keys.is_in(held_out_keys(splits).tolist()).to_numpy(), 1, 2))
    return mols[np.lexsort((mols, _unit(keys.to_list(), "order"), group))]


def _checked(part: int, rows: pl.DataFrame, seeds: pl.DataFrame, summary: pl.DataFrame, wrong: pl.DataFrame, per: pl.DataFrame,
             own: pl.DataFrame, held: list[str], blocked: np.ndarray, groups: np.ndarray) -> None:
    """Raise if a part breaks what the module's head says of the rows."""
    training = summary.filter(pl.col("unblocked").not_())
    masked = pl.concat([rows.select("mol_id", "key", "skel"), wrong.select("mol_id", "key", "skel")]).join(training, on="mol_id", how="semi")
    lists = ("mol_id", pl.col("seed") < 0)
    faults = {"a held-out key among a training owner's rows": masked.filter(pl.col("key").is_in(held)).height,
              "a held-out key among the seeds": seeds.filter(pl.col("key").is_in(held)).height,
              "a blocked skeleton among a training owner's rows": int(np.isin(masked["skel"].to_numpy(), blocked).sum()),
              "an owner unblocked that is not held out, or the reverse, or unmarked": summary.height - summary.join(own, on="mol_id").filter(
                  pl.col("unblocked") == pl.col("own").is_in(held)).height,
              "an owner's key among its rows": pl.concat([rows.select("mol_id", "key"), wrong.select("mol_id", "key")]).join(own, on="mol_id").filter(
                  pl.col("key") == pl.col("own")).height,
              "an identity twice in one list": int(rows.select(pl.struct(*lists, "ident").is_duplicated().sum()).item())
              + int(wrong.select(pl.struct("mol_id", "group", "ident").is_duplicated().sum()).item()),
              "rows of no owner of the part": rows.join(summary, on="mol_id", how="anti").height + wrong.join(summary, on="mol_id", how="anti").height,
              "a list not contiguous or not in order": int(rows.with_row_index("at").group_by(*lists).agg(
                  ok=(pl.col("order") == pl.col("at") - pl.col("at").min()).all()).select((~pl.col("ok")).sum()).item())
              + int(wrong.with_row_index("at").group_by("mol_id", "group").agg(
                  ok=(pl.col("order") == pl.col("at") - pl.col("at").min()).all()).select((~pl.col("ok")).sum()).item()),
              "an owner's counts are not its rows": summary.join(rows.group_by("mol_id").agg(
                  a=(pl.col("seed") >= 0).sum(), b=(pl.col("seed") < 0).sum()), on="mol_id", how="left").filter(
                  (pl.col("rows") != pl.col("a").fill_null(0)) | (pl.col("self_rows") != pl.col("b").fill_null(0))).height,
              "a formula's count is not its rows": per.join(wrong.group_by("mol_id", "group").agg(a=pl.len()), on=["mol_id", "group"], how="left").filter(
                  pl.col("rows") != pl.col("a").fill_null(0)).height,
              "a row in its owner's formula among the wrong formulas": int((groups[wrong["mol_id"].to_numpy()] == wrong["group"].to_numpy()).sum()),
              "a key twice among an owner's seeds": int(seeds.select(pl.struct("mol_id", "key").is_duplicated().sum()).item()),
              "a key on a row of another skeleton than the owner's": rows.filter(pl.col("key").is_not_null()).join(own, on="mol_id").filter(
                  pl.col("skel") != pl.col("own_skel")).height + wrong.filter(pl.col("key").is_not_null()).height,
              "a row of the owner's skeleton without a key": rows.join(own, on="mol_id").filter(
                  (pl.col("skel") == pl.col("own_skel")) & pl.col("key").is_null()).height}
    if any(faults.values()):
        raise ValueError(f"part {part}: {({k: v for k, v in faults.items() if v})}")


def _write(parts: Path, n: int, frames: dict[str, pl.DataFrame]) -> None:
    """A part's files, its owners file last (it marks the part as made)."""
    for name in ("rows", "seeds", "decoy_rows", "decoy_owners", "owners"):
        tmp = parts / f"{name}_{n:04d}.tmp"
        frames[name].write_parquet(tmp)
        tmp.rename(tmp.with_suffix(".parquet"))


def build_rows(out: Path, splits: Path, workers: int, limit: int | None = None, stop: int | None = None, into: str | None = None) -> None:
    """Stage 3: the rows, part by part in `build_order` (`out`/parts/; a rerun makes the parts that are
    missing). The workers make an owner's lists whole from memory-mapped inputs; here a part's products are
    matched with database rows (`_Database`), checked and written while the workers make the next part. Its
    owners file is written last: the parts with one are a table a reader can use while the rest is made
    (`parts/inputs.json` says from what, `parts/order.npy` which owners part n holds: order[n * PART:(n + 1) *
    PART]). `stop`: the first `stop` parts only, as the whole build makes them; a later run goes on from there.
    `into`: the parts directory's name under `out`, in place of parts/ (or parts_LIMIT/): a build from new
    inputs while readers use the old parts."""
    start = time.time()
    store = IsomerStore(STORE, splits)
    blocked, held = store.blocked_skeletons(), held_out_keys(splits).tolist()
    if not (out / GRAPHS / "manifest.json").exists():
        raise ValueError("the seed graphs are not made: run `graphs`")
    mols = build_order(out, splits)[:limit]
    owners_r = pl.read_parquet(out / "owners_r.parquet")
    r = owners_r["r"].to_numpy()
    if not (out / FAR_SIM).exists():  # seeds made before `build_seeds` wrote it
        _save_array(out / FAR_SIM, _far_sims(store, pl.read_parquet(out / "world.parquet"), np.load(out / "far.npy")))
        _log(start, f"far seeds' similarities saved ({FAR_SIM})")
    w_graph = _world_graphs(store, pl.read_parquet(STRUCTURES, columns=["smiles"])["smiles"],
                            pl.read_parquet(out / "world.parquet", columns=["store_row", "lib_mol_id"]), SeedGraphs(out / GRAPHS))
    parts = out / (into or ("parts" if limit is None else f"parts_{limit}"))
    parts.mkdir(parents=True, exist_ok=True)
    inputs = json.dumps(_inputs(store, splits, out), indent=1)
    if (parts / "inputs.json").exists() and (parts / "inputs.json").read_text() != inputs:
        raise ValueError(f"{parts} holds parts made from other inputs: move it away")
    if (parts / "order.npy").exists() and not np.array_equal(np.load(parts / "order.npy"), mols):
        raise ValueError(f"{parts} holds parts made in another order: move it away")
    (parts / "inputs.json").write_text(inputs)
    np.save(parts / "order.npy", mols)
    todo = [(n, lo) for n, lo in enumerate(range(0, len(mols), PART)[:stop]) if not (parts / f"owners_{n:04d}.parquet").exists()]
    groups = _touched(store, out, splits)
    database = _Database(store, out, groups)
    group_of = store.anchors.group.astype(np.int64)
    _log(start, f"{len(blocked)} blocked skeleton digests; {len(todo)} parts to make; store rows of {len(groups)} groups sorted; "
                f"{int((w_graph >= 0).sum())} of {len(w_graph)} seed-world structures in structures.arrow")
    totals: dict[str, float] = {}
    workers_used = Workers()  # per worker its last `process()` reading
    scope = Scope()  # the job's cgroup: workers included

    def submit(pool: ProcessPoolExecutor, lo: int) -> list:
        chunk = mols[lo:lo + PART].tolist()
        return [pool.submit(_owners, chunk[i:i + OWNER_CHUNK]) for i in range(0, len(chunk), OWNER_CHUNK)]

    # An executor: a killed worker ends the stage instead of hanging it. One for the build: the workers hold
    # nothing an owner leaves behind but the generator's small caches.
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _init, (splits, out, held, w_graph)) as pool:
        pending = submit(pool, todo[0][1]) if todo else []
        for k, (n, lo) in enumerate(todo):
            clock = time.time()
            made = [f.result() for f in pending]
            for *_, reading in made:
                workers_used.add(reading)
            frames = {name: pl.concat([m[0][name] for m in made]) for name in made[0][0]}
            counts = {name: sum(m[1][name] for m in made) for name in made[0][1]}
            generated = time.time() - clock
            both = pl.concat([frames["rows"], frames["wrong"]])
            need = database.missing(database.pairs(both["group"].to_numpy(), both["skel"].to_numpy())[1])
            asked = [pool.submit(_row_digests, need[i:i + ROW_CHUNK]) for i in range(0, len(need), ROW_CHUNK)]
            pending = submit(pool, todo[k + 1][1]) if k + 1 < len(todo) else []  # the next part, behind the digests
            digested = [f.result() for f in asked]
            for *_, reading in digested:
                workers_used.add(reading)
            learnt = np.concatenate([d for d, *_ in digested]) if asked else np.zeros((0, 2), np.uint64)
            counts["digest_seconds"] = sum(t for _, t, _ in digested)
            database.learn(need, learnt)
            database.keep(need, learnt, f"{parts.name}_{n:04d}_{time.time_ns()}")
            rows, claimed = database.resolve(frames["rows"], mols, r)
            wrong, claimed_wrong = database.resolve(frames["wrong"], mols, r)
            made_own = frames["own"]
            frames = {"rows": rows.drop("group"), "seeds": frames["seeds"], "owners": frames["owners"],
                      "decoy_rows": wrong, "decoy_owners": frames["wrong_owners"]}
            mine = mols[lo:lo + PART]
            own = pl.DataFrame({"mol_id": mine.astype(np.uint32), "own": owners_r["key"].gather(mine)}).join(made_own, on="mol_id", how="left")
            _checked(n, frames["rows"], frames["seeds"], frames["owners"], wrong, frames["decoy_owners"], own, held, blocked, group_of)
            _write(parts, n, frames)
            (parts / f"counts_{n:04d}.json").write_text(json.dumps(counts | {"rows_read": len(need), "claimed_twice": claimed + claimed_wrong}))
            for name, value in counts.items():
                totals[name] = totals.get(name, 0) + value
            peak = process()["peak_rss_gb"], workers_used.report()["largest_peak_rss_gb"]
            summary = frames["owners"]
            _log(start, f"part {n}: owners {lo + summary.height} of {len(mols)}, {rows.height} rows, {wrong.height} wrong-formula rows, "
                        f"made {summary['made'].is_not_null().mean():.3f}, short {summary['short'].mean():.3f}, "
                        f"in a database {(rows['db_row'] >= 0).mean():.3f}; owners' CPU {counts['seconds']:.0f} s "
                        f"({counts['seconds'] / summary.height:.3f} an owner; {counts['examined'] / summary.height:.0f} exchanges, "
                        f"{counts['rdkit'] / summary.height:.2f} through RDKit), {len(need)} store rows read ({counts['digest_seconds']:.0f} CPU-s), masks dropped {counts['dropped']} "
                        f"of {counts['checked']}; waited {generated:.0f} s for the workers, part in {time.time() - clock:.0f} s; "
                        f"peak GiB here {peak[0]:.1f}, largest worker {peak[1]:.1f}")
    scope.stop()
    used, job, main = workers_used.report(), scope.report(), process()
    _log(start, f"made: CPU-h workers {used['cpu_s'] / 3600:.2f} at their last task (owners "
                f"{totals.get('seconds', 0) / 3600:.2f}, store rows' digests {totals.get('digest_seconds', 0) / 3600:.2f}), "
                f"main {main['cpu_s'] / 3600:.2f}; peak GiB main {main['peak_rss_gb']:.1f}, largest worker "
                f"{used['largest_peak_rss_gb']:.1f}; job scope {json.dumps(job)}")


def build_deleted(out: Path, splits: Path, workers: int) -> None:
    """Stage 4: per owner, the database identities of its formula above its `r` (`out`/deleted.parquet)."""
    start = time.time()
    store = IsomerStore(STORE, splits)
    owners = pl.read_parquet(out / "owners_r.parquet")
    a = store.anchors
    ok = owners["status"].is_null().to_numpy()
    a_max = np.where(ok, owners["r"].to_numpy(), 1.0).astype(np.float32)
    args = (store.fp, store.group_off.astype(np.int64), store.group_rep.astype(np.int64), np.ascontiguousarray(a.fp, np.uint64),
            a.group.astype(np.int64), a.own.astype(np.int64), a_max)
    count = np.zeros(len(ok), np.int64)
    _above(*args, count, np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64))
    offsets = np.concatenate([[0], np.cumsum(count)])
    rows, sims = np.zeros(offsets[-1], np.int64), np.zeros(offsets[-1], np.float32)
    _above(*args, count, rows, sims, offsets[:-1].copy())
    _log(start, f"{len(rows)} deleted rows of {int((count > 0).sum())} owners; {len(np.unique(rows))} identities")
    which, inverse = np.unique(rows, return_inverse=True)
    keys = store.metric_keys(which, workers)[inverse]
    pl.DataFrame({"mol_id": np.repeat(np.arange(len(ok), dtype=np.uint32), count), "row": rows, "tanimoto": sims,
                  "key": keys.astype(str)}).write_parquet(out / "deleted.parquet")
    _log(start, "saved")


def seal(out: Path, splits: Path, limit: int | None = None, into: str | None = None) -> None:
    """Stage 5: the parts as the tables of the module's head (streamed: the rows are tens of millions), and the
    manifest, written last. The parts were checked as they were made. With `limit`, the tables of the first
    `limit` owners of `build_order` (`rows --limit`): the other owners are in owners.parquet without rows, their
    status saying so, and the manifest's `limit` says the tables are not whole. `into`: `rows`' (the tables
    then go to OUT/INTO/sealed/, beside the tables sealed from parts/, deleted.parquet staying in OUT)."""
    store = IsomerStore(STORE, splits)
    parts = out / (into or ("parts" if limit is None else f"parts_{limit}"))
    dest = out if into is None else parts / "sealed"
    dest.mkdir(exist_ok=True)
    inputs = _inputs(store, splits, out)
    if json.loads((parts / "inputs.json").read_text()) != json.loads(json.dumps(inputs)):
        raise ValueError("the parts were made from other inputs")
    owners = pl.read_parquet(out / "owners_r.parquet")
    summary = pl.read_parquet(sorted(parts.glob("owners_*.parquet")))
    expected = np.load(parts / "order.npy")[:limit]  # with `rows --parts N`, `--limit N * PART` seals the parts made
    if limit is None and len(expected) != int(owners["status"].is_null().sum()):
        raise ValueError("the parts are not of every owner")
    if summary.height != len(expected) or not np.array_equal(np.sort(summary["mol_id"].to_numpy()), np.sort(expected)):
        raise ValueError(f"{summary.height} owners in the parts, {len(expected)} expected: run `rows` to the end")
    rows = pl.scan_parquet(sorted(parts.glob("rows_*.parquet")))  # in part order: an owner's rows are contiguous and by `order`
    rows.filter(pl.col("seed") >= 0).sink_parquet(dest / "rows.parquet", maintain_order=True)
    rows.filter(pl.col("seed") < 0).sink_parquet(dest / "self.parquet", maintain_order=True)
    pl.scan_parquet(sorted(parts.glob("seeds_*.parquet"))).sink_parquet(dest / "seeds.parquet", maintain_order=True)
    made = sorted(p.name.removeprefix("decoy_") for p in parts.glob("decoy_owners_*.parquet"))
    if made != sorted(p.name for p in parts.glob("owners_*.parquet")):
        raise ValueError(f"{len(made)} parts have their wrong-formula rows: run `rows` to the end")
    pl.scan_parquet([parts / f"decoy_rows_{name.removeprefix('owners_')}" for name in made]).sink_parquet(dest / "rows_decoy.parquet", maintain_order=True)
    per_formula = pl.read_parquet([parts / f"decoy_{name}" for name in made])
    per_formula.write_parquet(dest / "owners_decoy.parquet")
    first = summary["rows"].cast(pl.Int64).cum_sum() - summary["rows"]
    summary = owners.rename({"status": "unread"}).join(summary.with_columns(first=first, part_order=pl.int_range(pl.len())), on="mol_id", how="left").sort(
        "part_order", "mol_id", nulls_last=True).drop("part_order").with_columns(
        status=pl.when(pl.col("rows").is_not_null()).then(None).when(pl.col("unread").is_null()).then(
            pl.lit(f"not among the first {limit} owners")).otherwise(pl.col("unread"))).drop("unread")
    summary.write_parquet(dest / "owners.parquet")
    per = summary["rows"].fill_null(0)

    def count(name: str, what: pl.Expr | None = None) -> int:
        return int(pl.scan_parquet(dest / f"{name}.parquet").select(pl.len() if what is None else what).collect().item())

    at = (pl.scan_parquet(dest / "rows.parquet").with_row_index("at").group_by("mol_id").agg(
        first=pl.col("at").min(), ok=(pl.col("order") == pl.col("at") - pl.col("at").min()).all()).collect(engine="streaming"))
    if not at["ok"].all() or at.join(summary.select(pl.col("mol_id").cast(pl.UInt32), "first"), on="mol_id").filter(
            pl.col("first") != pl.col("first_right")).height:
        raise ValueError("rows.parquet is not in the owners' order")
    counts: dict[str, int] = {}
    for path in sorted(parts.glob("counts_*.json")):
        for name, value in json.loads(path.read_text()).items():
            counts[name] = counts.get(name, 0) + value
    manifest = {"inputs": inputs} | {
        "limit": limit, "owners": summary.height, "owners_with_rows": int((per > 0).sum()), "rows": count("rows"), "self_rows": count("self"),
        "seeds": count("seeds"), "in_database": count("rows", (pl.col("db_row") >= 0).sum()),
        "decoy": {"owners": per_formula["mol_id"].n_unique(), "formulas": per_formula.height, "rows": count("rows_decoy"),
                  "formulas_without_rows": int((per_formula["rows"] == 0).sum()), "in_database": count("rows_decoy", (pl.col("db_row") >= 0).sum())},
        "rows_per_owner": {str(q): float(summary["rows"].drop_nulls().quantile(q)) for q in (.05, .25, .5, .75, .95)},
        "made": int(summary["made"].is_not_null().sum()), "short": int(summary["short"].fill_null(False).sum()),
        # Products the masks were asked about (every product of a training owner's lists the generator kept
        # but the owner's own key) and those they left out; store rows whose identity digests were read.
        "masks": {"checked": int(counts.get("checked", 0)), "dropped": int(counts.get("dropped", 0))},
        "store_rows_read": int(counts.get("rows_read", 0)), "claimed_twice": int(counts.get("claimed_twice", 0)),
        # Exchanges the lists examined (their work budget's measure), and products made through RDKit.
        "exchanges_examined": int(counts.get("examined", 0)), "rdkit_products": int(counts.get("rdkit", 0)),
        "seeds_made_from_smiles": int(counts.get("seeds_made", 0)), "owner_cpu_seconds": float(counts.get("seconds", 0.0)),
        "digest_cpu_seconds": float(counts.get("digest_seconds", 0.0)),
        "tables": {name: file_digest((out if name == "deleted" else dest) / f"{name}.parquet") for name in ("rows", "self", "seeds", "owners", "deleted", "rows_decoy", "owners_decoy")}}
    if manifest["decoy"]["rows"] != int(per_formula["rows"].sum()):
        raise ValueError("the wrong-formula rows and their owners disagree")
    if manifest["rows"] != int(per.sum()):
        raise ValueError("the rows table and the owners disagree")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("inputs", "tables")}, indent=1), flush=True)


# --- serving -------------------------------------------------------------------------------------------------
# The serving cascade's generation stage: a query's rows made the way an owner's are, so a model is served the
# lists it was trained on. Per query its best formulas (database groups, best first: the cascade's scorer
# chooses them) and its seeds (`seeds_of`: analog structures, `casmi.e2s.seeds.analog_seeds`, and its best
# database rows, in turn); per formula `BUDGET[i]` products under the work budget (`products.EXCHANGES`
# exchanges examined a product: the same list on any machine), no masks (a test query has none to keep out).
# A product that is a database row of its formula is marked with that row (`db_row`: the database already
# scores it), by graph exactly as the training rows' db_row is (`_Database.resolve`): among all the formula's
# rows of the product's skeleton digest, those whose identity digest as drawn or as the canonical tautomer
# (`products.database_identities`: as drawn the database's per-row array; as the canonical tautomer read from
# the tautomer-digest store, or made by RDKit for a row it lacks) is the product's, as their identity's
# representative row (`ident`), the lowest if two.

SERVE_SEEDS = 50  # seeds a query
SERVE_POOL = 25  # of them, at most this many of its best database rows
SERVE_WALL = 1800.0  # seconds all queries' generation may take: those not made by then have no generated rows
SERVE_SCHEMA = {"query": pl.Int64, "group": pl.Int32, "order": pl.UInt16,
                **{k: ROW_SCHEMA[k] for k in ("skel", "ident", "seed", "site", "depth", "sub", "cores", "rate", "db_row")}}
_S: dict = {}


@dataclasses.dataclass
class Query:
    query: int
    groups: list[int]  # the database's formula groups, best first
    seeds: list[str | Seed | None]  # a SMILES, or its `Seed` read from structures.arrow (`stored_seeds`)
    library: list[bool]  # per seed: a library structure (an analog, or a database row the library holds: `seeds_of`)


class ServedRows:
    """A database's rows by skeleton digest, a formula group at a time (sorted once a process, when a product of
    the group asks), matched to products by their identity digests (`products.database_identities`). `database`,
    as `casmi.e2s.pack.Pack` carries them: `meta` (its store `build`), per group `group_off`, per row `skel`
    (`casmi.structure.skeleton`'s digest), `ident` (its identity's representative row: itself, or for a tautomeric
    duplicate the row it duplicates), `identity` (the digest as drawn: `casmi.structure.digests.DigestStore`'s)
    and `smiles(rows)`. A row's canonical-tautomer digest is asked only where its drawing is not the product:
    from the tautomer-digest store at `identities` (`read_identities`) if it holds the row, else made here by
    RDKit, once a process (rows a skeleton reaches: ~0.025 CPU-s a query; every row's, once ever, would be
    about 140 CPU-h)."""

    def __init__(self, database, identities: Path | None = None):  # noqa: ANN001 - a Pack, or what has its arrays
        self.database = database
        self.groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        stored = pl.DataFrame(schema=IDENTITY_SCHEMA) if identities is None else read_identities(identities, database.meta["build"])
        stored = stored.select("row", "canonical").unique("row").sort("row")
        self.stored_rows, self.stored = stored["row"].to_numpy(), stored["canonical"].to_numpy()  # ~16 bytes a row
        self.made: dict[int, int] = {}  # rows the store lacks, made here

    def _tautomer(self, rows: np.ndarray) -> np.ndarray:
        at = np.searchsorted(self.stored_rows, rows)
        held = at < len(self.stored_rows)
        held[held] = self.stored_rows[at[held]] == rows[held]
        out = np.zeros(len(rows), np.uint64)
        out[held] = self.stored[at[held]]
        for i in np.flatnonzero(~held).tolist():
            row = int(rows[i])
            if row not in self.made:
                self.made[row] = database_identities(self.database.smiles([row])[0])[1]
            out[i] = self.made[row]
        return out

    def _group(self, group: int) -> tuple[np.ndarray, np.ndarray]:
        found = self.groups.get(group)
        if found is None:
            lo, hi = int(self.database.group_off[group]), int(self.database.group_off[group + 1])
            skel = np.asarray(self.database.skel[lo:hi])
            order = np.argsort(skel, kind="stable")
            found = self.groups[group] = skel[order], lo + order
        return found

    def match(self, group: int, skel: np.ndarray, ident: np.ndarray) -> np.ndarray:
        """Per product (its skeleton and identity digests) the representative row of the group's rows that
        are it, as drawn or as their canonical tautomer (the lowest if two); -1 where none is."""
        digests, rows = self._group(group)
        skel = np.asarray(skel, np.uint64)  # searchsorted compares uint64 with int64 as signed
        lo, hi = np.searchsorted(digests, skel, "left"), np.searchsorted(digests, skel, "right")
        count = hi - lo
        at = np.repeat(np.arange(len(skel)), count)
        row = rows[np.arange(len(at)) - np.repeat(np.cumsum(count) - count - lo, count)]  # each product's lo:hi
        want = np.asarray(ident, np.uint64)[at]
        hit = np.asarray(self.database.identity[row]) == want
        ask = np.flatnonzero(~hit)
        hit[ask] = self._tautomer(row[ask]) == want[ask]
        out = np.full(len(skel), np.iinfo(np.int64).max, np.int64)
        np.minimum.at(out, at[hit], np.asarray(self.database.ident[row[hit]]).astype(np.int64))
        out[out == np.iinfo(np.int64).max] = -1
        return out


def seeds_of(analogs: list[str], pool: list[tuple[str, bool]], n: int = SERVE_SEEDS) -> list[tuple[str, bool]]:
    """Analog and pool seeds in turn (an analog first), a SMILES once, the first `n`: (SMILES, a library
    structure). `pool` is the best database rows as (SMILES, a library structure). A seed is flagged as a
    library structure if it is one by any of its entries: every analog, and a database row the library holds.
    That is training's definition (`_library`: a world seed that is a library row)."""
    flagged = [(s, True) for s in analogs], list(pool)
    turn = [s for pair in zip(*flagged, strict=False) for s in pair]
    rest = flagged[0][len(pool):] if len(analogs) > len(pool) else flagged[1][len(analogs):]
    library: dict[str, bool] = {}
    for smiles, flag in [*turn, *rest]:
        library[smiles] = library.get(smiles, False) or flag
    return list(library.items())[:n]


def stored_seeds(path: Path, smiles: list[str]) -> dict[str, Seed]:
    """The `Seed`s of those of `smiles` structures.arrow (`graphs`, `seed_graphs`) in `path` holds."""
    graphs = SeedGraphs(path)
    return {s: graphs.seed(at) for s in smiles if (at := graphs.find(s)) >= 0}


def _serve_init(database, tables: Path, budget: tuple[int, ...], identities: Path | None = None) -> None:  # noqa: ANN001
    """`database`: a pack's path (opened here, mapped: `casmi.e2s.pack.Pack`) or the database itself."""
    RDLogger.DisableLog("rdApp.*")
    if isinstance(database, Path):
        from casmi.e2s.pack import Pack

        database = Pack(database)
    _S.update(database=database, rows=ServedRows(database, identities), generator=Generator.load(tables), budget=budget)


def _served(query: int) -> dict:
    return {"query": query, "frames": [], "products": 0, "database": 0, "short": 0, "cpu_seconds": 0.0}


def _serve_one(task: Query) -> dict:
    start, out = time.process_time(), _served(task.query)
    generator, database, rows = _S["generator"], _S["database"], _S["rows"]
    coded = generator.seeds(task.seeds, task.library)  # coded once for every formula
    for group, count in zip(task.groups, _S["budget"], strict=False):
        made = generator.products(coded, normal(database.formula(group)), count)
        db_row = rows.match(group, made.skel, made.ident)
        out["products"] += len(made)
        out["database"] += int((db_row >= 0).sum())
        out["short"] += made.short
        out["frames"].append(pl.DataFrame({
            "query": np.full(len(made), task.query, np.int64), "group": np.full(len(made), group, np.int32),
            "order": np.arange(len(made)), "skel": made.skel, "ident": made.ident, "seed": made.seed, "site": made.site,
            "depth": made.depth, "sub": pl.Series([made.subs[i] for i in made.sub.tolist()], dtype=pl.String),
            "cores": made.cores, "rate": made.rate, "db_row": db_row}, schema=SERVE_SCHEMA))
    out["cpu_seconds"] = time.process_time() - start
    return out


def serve(database, queries: list[Query], tables: Path = TABLES, workers: int = 0,  # noqa: ANN001
          budget: tuple[int, ...] = BUDGET, wall: float = SERVE_WALL, identities: Path | None = None) -> tuple[pl.DataFrame, dict]:
    """The queries' generated rows (`SERVE_SCHEMA`: a (query, formula)'s contiguous, by `order`), by the generator
    of `tables` (`products.Generator.load`: the training rows' by default), and counts. `database`: a pack's
    path (`casmi.e2s.pack.Pack`; each worker opens it mapped), or the database itself (sent to each worker, so
    not a mapped one: a Pack's arrays would be copied). `identities`: a tautomer-digest store of the database's
    rows (`read_identities`), read once a process; rows it lacks are made by RDKit as asked. A query not
    made within `wall` seconds of the start (`abandoned`: slow, or its worker died) or whose generation raised
    (`failed`) has no rows; the others keep theirs, so no seed costs a session its answer."""
    start = time.monotonic()
    init = (database, tables, budget, identities)
    parts, abandoned, failed = [], 0, 0
    if workers:
        from casmi.e2s.pack import Pack

        if isinstance(database, Pack):
            raise ValueError("workers open a pack themselves: give its path")
        with mp.get_context("forkserver").Pool(workers, _serve_init, init) as pool:  # leaving it terminates the workers
            pending = [pool.apply_async(_serve_one, (task,)) for task in queries]
            for task, result in zip(queries, pending, strict=True):
                try:
                    parts.append(result.get(max(0.0, start + wall - time.monotonic())))
                except mp.TimeoutError:  # not made in time, or its worker died: the pool never completes it
                    abandoned += 1
                    parts.append(_served(task.query))
                except Exception as error:  # noqa: BLE001 - whatever a seed raises costs that query its rows only
                    print(f"generation failed for query {task.query}: {error!r}", flush=True)
                    failed += 1
                    parts.append(_served(task.query))
    else:
        _serve_init(*init)
        for task in queries:
            if time.monotonic() - start >= wall:
                abandoned += 1
                parts.append(_served(task.query))
                continue
            try:
                parts.append(_serve_one(task))
            except Exception as error:  # noqa: BLE001
                print(f"generation failed for query {task.query}: {error!r}", flush=True)
                failed += 1
                parts.append(_served(task.query))
    frames = [f for p in parts for f in p["frames"]]
    rows = pl.concat(frames) if frames else pl.DataFrame(schema=SERVE_SCHEMA)
    stats = {key: int(sum(p[key] for p in parts)) for key in ("products", "database", "short")}
    stats |= {"queries": len(queries), "abandoned": abandoned, "failed": failed, "rows": rows.height,
              "seconds": time.monotonic() - start, "cpu_seconds": float(sum(p["cpu_seconds"] for p in parts)),
              "cpu_seconds_max": float(max((p["cpu_seconds"] for p in parts), default=0.0)),
              "seeds": sum(len(t.seeds) for t in queries), "seeds_stored": sum(isinstance(s, Seed) for t in queries for s in t.seeds)}
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("seeds", "cuts", "graphs", "extend", "rows", "deleted", "seal"))
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="rows, seal: the first LIMIT owners only, from their own parts directory")
    ap.add_argument("--parts", type=int, help="rows: the first PARTS parts only")
    ap.add_argument("--into", help="rows, seal: the parts directory's name under OUT (default parts, or parts_LIMIT)")
    ap.add_argument("--precut", type=Path, help="extend: a parquet of (smiles, key, core, sub), `products.cuts` of each")
    args = ap.parse_args()
    if args.stage == "seeds":
        build_seeds(args.out, args.splits)
    elif args.stage == "cuts":
        build_cuts(args.out, args.splits, args.workers)
    elif args.stage == "graphs":
        build_graphs(args.out, args.workers)
    elif args.stage == "extend":
        extend_graphs(args.out, args.precut, args.workers)
    elif args.stage == "rows":
        build_rows(args.out, args.splits, args.workers, args.limit, args.parts, args.into)
    elif args.stage == "deleted":
        build_deleted(args.out, args.splits, args.workers)
    else:
        seal(args.out, args.splits, args.limit, args.into)


if __name__ == "__main__":
    main()
