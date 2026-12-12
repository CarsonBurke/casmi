"""Switch decoys: each training structure's one-edit neighbours under the edit search's own operator, and its switch
fingerprint bits.

The edit beam (`scripts/editsearch/beam.py`) reaches a query's truth one 2-switch (`casmi.generate.switch`) at a
time, and its rounds rank a parent's products against one another: competitors one edit from each other, which no
decoy table holds (the same-formula decoys are other database structures, the hard ones the database's most similar
isomers). Here every owner's switch products are enumerated (`expand`), the owner itself and the `--exclude`
structures aside, and a uniform sample of `--per-mol` of them, distinct under the metric, become its decoys
(`InverseTrainConfig.switch_decoys`). The switch preserves the formula, so every row is of its owner's.

Exclusions, by the grammar's `wl_hash` (a collision excludes one product more, never one less): each `--exclude`
structure and every structure one switch from it (`--exclude-neighbours`: the evaluated truths and their
neighbourhoods), and the `--exclude` structures alone (`--exclude-rows`: the rounds' candidates). Keys: a product
is keyed only where it can share one with a corpus or an excluded structure (`casmi.chem.keys_sharing`, against
every corpus and excluded SMILES), else null, which the trainer hashes by SMILES (`table_arrays`) and which equals
no corpus key. A product of an excluded structure's key (a drawing or tautomer of it the graph hash missed; the
candidates are keyed where their skeleton is a product's) is dropped. A product of
the owner's own key (a tautomer of it) is dropped, and of products of one key the first drawn is kept
(`key_duplicates`). The protected keys of a run's manifest are not known here: its veto masks them
(`scripts/inverse2/editft/switch_masks.py`).

The same pass writes `--bits` (npz): the owners' metric-key hashes (`casmi.inverse.data.key_hash`, ascending,
distinct: the first owner by mol_id of a key) and their packed switch fingerprints (`fingerprint`, bit b at byte
b // 8, bit b % 8: `np.unpackbits(..., bitorder="little")`, the encoder yardstick's layout), for the bit head
(`InverseTrainConfig.aux_bits`). An excluded owner (an evaluated truth, one switch from one, or a round candidate),
or one the grammar refuses, has none.

Outputs: `--out`.parquet sorted by mol_id, in draw order (mol_id, formula, key, smiles, same_formula, edit_name,
wl_hash), `--out`_fp/ (inverse-model fingerprints, same row order), their graphs in the graph cache,
`--out`_owners.parquet (mol_id, n_products: distinct products, itself aside; n_excluded: of them excluded; kept) and
`--out`.json (the inputs and counts).

    python -m casmi.data.switch_decoys --owners <train-structures.parquet> --exclude-neighbours <truths.parquet> \
        --exclude-rows <candidates.parquet> --out data/decoys/switch1 --bits <bits.npz>      (CPU)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
STRUCTURES = ROOT / "data/corpus/structures.parquet"
COLUMNS = ("mol_id", "formula", "key", "smiles", "same_formula", "edit_name", "wl_hash")
OWNER_SCHEMA = {"mol_id": pl.UInt32, "n_products": pl.UInt32, "n_excluded": pl.UInt32, "kept": pl.UInt32}
CHUNK = 2048

_EXCLUDED = np.zeros(0, np.uint64)


def _init(excluded: np.ndarray) -> None:
    global _EXCLUDED
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _EXCLUDED = excluded


def graph_hashes(smiles: list[str], neighbours: bool) -> np.ndarray:
    """The `wl_hash` of each structure the grammar takes and, with `neighbours`, of every one of its switch products."""
    from casmi.generate.switch import expand, from_smiles, wl_hash

    out = []
    for s in smiles:
        g = from_smiles(s) if s is not None else None
        if g is None:
            continue
        out.append(np.array([wl_hash(g.element, g.hs, g.bonds)], np.uint64))
        if neighbours:
            out.append(expand(g.element, g.hs, g.bonds, np.zeros((0, 32), np.uint64))[1].astype(np.uint64))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


def among(x: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """Whether each of `x` is in `sorted_set` (ascending): a binary search per element, where `np.isin` would sort
    the two million excluded hashes again for every owner."""
    if len(sorted_set) == 0:
        return np.zeros(len(x), bool)
    at = np.searchsorted(sorted_set, x).clip(max=len(sorted_set) - 1)
    return sorted_set[at] == x


def owner_products(mol_id: int, smiles: str, take: int, seed: int, excluded: np.ndarray):
    """(products, stats, bits) of one owner: up to `take` of its distinct switch products outside `excluded` (sorted
    `wl_hash`es), drawn uniformly (seed (`seed`, mol_id)), as (smiles, wl_hash) in draw order, the RDKit refusals
    skipped; (n_products, n_excluded); and its packed fingerprint (256 uint8) unless it is excluded (None). None for an owner the grammar refuses."""
    from casmi.generate.switch import (
        Graph,
        apply_switch,
        expand,
        fingerprint,
        from_smiles,
        to_smiles,
        wl_hash,
    )

    g = from_smiles(smiles)
    if g is None:
        return None
    rows, hashes, _, _ = expand(g.element, g.hs, g.bonds, np.zeros((0, 32), np.uint64))
    hashes = hashes.astype(np.uint64)
    own = np.uint64(wl_hash(g.element, g.hs, g.bonds))
    uniq, first = np.unique(hashes, return_index=True)
    first = first[uniq != own]
    out = among(hashes[first], excluded)
    bits = None if among(np.array([own]), excluded)[0] else fingerprint(g.element, g.hs, g.bonds).view(np.uint8)
    pool = first[~out]
    products = []
    for i in np.random.default_rng((seed, mol_id)).permutation(pool):
        if len(products) == take:
            break
        ok, b, h = apply_switch(g.bonds, g.hs, *rows[i, 3:])
        p = to_smiles(Graph(g.element, h, b)) if ok else None
        if p is not None:
            products.append((p, int(hashes[i])))
    return products, (len(first), int(out.sum())), bits


def chunk_products(part: list[tuple[int, str]], take: int, seed: int):
    """`owner_products` over a chunk of (mol_id, smiles): product rows (mol_id, draw, smiles, wl_hash), owner rows
    (mol_id, n_products, n_excluded) and the owners with bits (mol_id, packed rows)."""
    rows, stats, bit_ids, bits = [], [], [], []
    for mol_id, smiles in part:
        got = owner_products(mol_id, smiles, take, seed, _EXCLUDED)
        if got is None:
            stats.append((mol_id, 0, 0))
            continue
        products, counts, fp = got
        rows += [(mol_id, d, p, h) for d, (p, h) in enumerate(products)]
        stats.append((mol_id, *counts))
        if fp is not None:
            bit_ids.append(mol_id)
            bits.append(fp)
    return rows, stats, bit_ids, (np.stack(bits) if bits else np.zeros((0, 256), np.uint8))


def pooled(fn, parts: list, workers: int, excluded: np.ndarray, *args) -> list:
    """`fn(part, *args)` per part, in order, over `workers` processes (spawned: polars and numba threads do not
    survive a fork) that hold `excluded`."""
    if workers <= 1:
        _init(excluded)
        return [fn(p, *args) for p in parts]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(excluded,)) as ex:
        out = []
        for r in ex.map(fn, parts, *[[a] * len(parts) for a in args]):
            out.append(r)
            if len(out) % 20 == 0 or len(out) == len(parts):
                print(f"  {fn.__name__}: {len(out)} of {len(parts)} parts", flush=True)
        return out


def neighbour_smiles(smiles: list[str]) -> list[str]:
    """The SMILES of every distinct switch product of each structure (RDKit's refusals aside): the neighbourhoods
    excluded by key as well as by graph hash."""
    from casmi.generate.switch import Graph, apply_switch, expand, from_smiles, to_smiles

    out = []
    for s in smiles:
        g = from_smiles(s) if s is not None else None
        if g is None:
            continue
        rows, hashes, _, _ = expand(g.element, g.hs, g.bonds, np.zeros((0, 32), np.uint64))
        for i in np.unique(hashes, return_index=True)[1]:
            ok, b, h = apply_switch(g.bonds, g.hs, *rows[i, 3:])
            if ok and (p := to_smiles(Graph(g.element, h, b))) is not None:
                out.append(p)
    return out


def excluded_hashes(neighbour_smiles: list[str], row_smiles: list[str], workers: int) -> np.ndarray:
    """The sorted `wl_hash`es excluded: of `neighbour_smiles` and their switch products, and of `row_smiles`."""
    def parts(xs):
        return [xs[i : i + CHUNK] for i in range(0, len(xs), CHUNK)]

    a = pooled(graph_hashes, parts(neighbour_smiles), workers, np.zeros(0, np.uint64), True)
    b = pooled(graph_hashes, parts(row_smiles), workers, np.zeros(0, np.uint64), False)
    return np.unique(np.concatenate([np.zeros(0, np.uint64), *a, *b]))


def key_strings(keys: np.ndarray) -> pl.Series:
    """`keys_sharing`'s keys (bytes, b"": none) as strings, null for none."""
    return pl.Series("key", [k.decode() or None for k in keys.tolist()], dtype=pl.String)


def select(products: pl.DataFrame, own: pl.DataFrame, keys: np.ndarray, duplicate: np.ndarray, per_mol: int) -> pl.DataFrame:
    """The kept rows (`COLUMNS`): products (mol_id, draw, smiles, wl_hash) with their `keys` (b"": none can be a
    corpus structure's) and `duplicate` (a key an earlier draw of the owner holds), the owner's own key and the
    duplicates dropped, the first `per_mol` draws of each owner left; `own`: (mol_id, key, formula)."""
    t = (products.with_columns(key=key_strings(keys),
                               duplicate=pl.Series(duplicate))
         .join(own.select("mol_id", own_key="key", formula="formula"), on="mol_id", how="left", maintain_order="left"))
    t = t.filter(~pl.col("duplicate") & (pl.col("key").is_null() | (pl.col("key") != pl.col("own_key"))))
    return (t.sort("mol_id", "draw").filter(pl.int_range(pl.len()).over("mol_id") < per_mol)
            .select("mol_id", "formula", "key", "smiles", same_formula=pl.lit(True), edit_name=pl.lit("switch"),
                    wl_hash="wl_hash"))


def owner_bits(ids: np.ndarray, packed: np.ndarray, own: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(hashes ascending, packed rows): one row per metric key of the owners with bits, the lowest mol_id's."""
    from casmi.inverse.data import key_hash

    key = dict(zip(own["mol_id"].to_list(), own["key"].to_list(), strict=True))
    order = np.argsort(ids, kind="stable")
    h = np.array([key_hash(key[int(i)]) for i in ids[order]], np.int64)
    uniq, first = np.unique(h, return_index=True)
    return uniq, packed[order][first]


def run(args: argparse.Namespace) -> dict:
    from casmi.chem import key_duplicates, keys_sharing

    t0 = time.monotonic()

    def say(what: str) -> None:
        print(f"[{time.monotonic() - t0:7.0f} s] {what}", flush=True)
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.UInt32))
    own = corpus.join(pl.read_parquet(args.owners, columns=["mol_id"]).cast({"mol_id": pl.UInt32}), on="mol_id",
                      how="semi").sort("mol_id")
    near = pl.read_parquet(args.exclude_neighbours, columns=["mol_id"]).cast({"mol_id": pl.UInt32}).join(
        corpus, on="mol_id", how="left")
    assert near["smiles"].null_count() == 0, "an --exclude-neighbours structure without corpus SMILES"
    rows = pl.read_parquet(args.exclude_rows, columns=["smiles"])["smiles"].drop_nulls().unique()
    cands = rows.to_list()
    # Excluded by key too: the candidates and every drawing of the evaluated truths' neighbours (their tautomers and
    # other drawings have other graph hashes).
    rows = pl.concat([rows, pl.Series("smiles", sum(pooled(neighbour_smiles, [near["smiles"].to_list()[i : i + 64]
                                                                                  for i in range(0, near.height, 64)],
                                                           args.workers, np.zeros(0, np.uint64)), []),
                                      dtype=pl.String)]).unique()
    say(f"{rows.len()} structures excluded by key ({len(cands)} candidates)")
    excluded = excluded_hashes(near["smiles"].to_list(), cands, args.workers)
    say(f"{len(excluded)} graph hashes excluded")
    t1 = time.monotonic()
    pairs = list(zip(own["mol_id"].to_list(), own["smiles"].to_list(), strict=True))
    parts = pooled(chunk_products, [pairs[i : i + CHUNK] for i in range(0, len(pairs), CHUNK)], args.workers, excluded,
                   args.per_mol + args.per_mol // 2, args.seed)
    t2 = time.monotonic()
    products = pl.DataFrame([r for p in parts for r in p[0]], schema={"mol_id": pl.UInt32, "draw": pl.UInt32,
                            "smiles": pl.String, "wl_hash": pl.UInt64}, orient="row")
    stats = pl.DataFrame([r for p in parts for r in p[1]], schema=list(OWNER_SCHEMA)[:3], orient="row")
    bit_ids = np.array([i for p in parts for i in p[2]], np.int64)
    packed = np.concatenate([p[3] for p in parts])
    del parts
    # Keyed against the corpus and the excluded structures alike: a product of an excluded structure's key that the
    # graph hash missed (another drawing of it, a tautomer) is keyed, and dropped below.
    say(f"{products.height} products drawn for {own.height} owners")
    keys = keys_sharing(products["smiles"], pl.concat([corpus["smiles"], near["smiles"], rows]), args.workers)
    say(f"{int((keys != b'').sum())} products keyed")
    duplicate = key_duplicates(products["smiles"], products["mol_id"].to_numpy(), args.workers)
    say(f"{int(duplicate.sum())} within-owner duplicates")
    t3 = time.monotonic()
    own_key = products.select("mol_id").join(own.select("mol_id", "key"), on="mol_id", how="left", maintain_order="left")["key"]
    same_key = (key_strings(keys) == own_key).fill_null(False)
    # The excluded candidates' keys, gated the other way: only a candidate sharing a skeleton with a product is keyed.
    banned = pl.concat([near["key"], key_strings(keys_sharing(rows, products["smiles"], args.workers))]).drop_nulls().unique()
    keyed_banned = key_strings(keys).is_in(banned.implode()).fill_null(False).to_numpy()
    say(f"{banned.len()} excluded keys; {int(keyed_banned.sum())} products of them")
    out = select(products.filter(~keyed_banned), own, keys[~keyed_banned], duplicate[~keyed_banned], args.per_mol)
    stats = (stats.join(out.group_by("mol_id").agg(kept=pl.len()), on="mol_id", how="left")
             .with_columns(pl.col("kept").fill_null(0)).cast(OWNER_SCHEMA).sort("mol_id"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out.with_suffix(".parquet"))
    stats.write_parquet(args.out.with_name(args.out.name + "_owners.parquet"))
    hashes, bit_rows = owner_bits(bit_ids, packed, own)
    np.savez(args.bits, hash=hashes, packed=bit_rows)
    from casmi.inverse.data import build_fp_store
    from casmi.molgraph import graph_cache

    build_fp_store(out["smiles"].to_list(), args.out.with_name(args.out.name + "_fp"), args.workers)
    graph_cache().rows(out["smiles"], workers=args.workers)
    t4 = time.monotonic()
    rep = {"owners": own.height, "owners_refused": int((stats["n_products"] == 0).sum()), "excluded_hashes": len(excluded),
           "exclude_neighbours": near.height, "exclude_rows": len(cands), "excluded_by_key": rows.len(), "per_mol": args.per_mol, "seed": args.seed,
           "rows": out.height, "rows_keyed": int(out["key"].is_not_null().sum()),
           "drawn": products.height, "drawn_excluded_key": int(keyed_banned.sum()),
           "drawn_own_key": int(same_key.sum()), "drawn_duplicate": int(duplicate.sum()),
           "owners_short": int((stats["kept"] < args.per_mol).sum()),
           "products_median": float(stats["n_products"].median()),
           "owners_touching_exclusions": int((stats["n_excluded"] > 0).sum()),
           "bit_owners": len(bit_ids), "bit_keys": len(hashes),
           "seconds": {"exclusions": round(t1 - t0), "products": round(t2 - t1), "keys": round(t3 - t2),
                       "write_fp_graphs": round(t4 - t3)},
           "inputs": {"owners": str(args.owners), "exclude_neighbours": str(args.exclude_neighbours),
                      "exclude_rows": str(args.exclude_rows)}}
    args.out.with_suffix(".json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owners", type=Path, required=True, help="a parquet of the training structures' mol_ids")
    ap.add_argument("--exclude-neighbours", type=Path, required=True,
                    help="a parquet of mol_ids excluded with their one-switch neighbourhoods")
    ap.add_argument("--exclude-rows", type=Path, required=True, help="a parquet of SMILES excluded")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bits", type=Path, required=True)
    ap.add_argument("--per-mol", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
