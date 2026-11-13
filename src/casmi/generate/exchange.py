"""Candidates the databases lack: a seed structure with one substituent exchanged for another.

`casmi.generate.pipeline` and `casmi.generate.guided` apply 14 hand-written edits. Here the groups are read from
the natural products themselves (`casmi.studies.mmp_reach`, whose cuts these are): a seed is cut at each acyclic
single bond between heavy atoms and at each hydrogen, and on each core every vocabulary substituent that gives
the product a wanted formula is put in place of the one that was there. A product keeps at least half of its
heavy atoms in the seed's core. A removal is the hydrogen substituent, an addition a cut at a hydrogen.

The seeds are what a query's spectrum retrieves, ranked (`rank`, 0 first); the formulas are the query's, one or
several (the served pipeline assigns none: its pool is a mass window). Nothing here reads a truth. Seeds are cut
as the stereo-free canonical tautomer that `casmi.chem.metric_key` hashes, so products carry no stereo.
The cuts are `casmi.generate.cuts`'.

    python -m casmi.generate.exchange --seeds SEEDS.parquet --formulas FORMULAS.parquet \\
        --vocabulary data/tmp/mmp_20261109/vocabulary.parquet --out OUT.parquet

SEEDS is (qid, rank, seed_ik14, seed_smiles), FORMULAS (qid, formula). OUT has one row per (qid, ik14), the
table `casmi.e2s.score --table` reads: qid, ik14, smiles, formula, source, and the provenance of the product's
best-placed route (seed, seed_rank, sub: the substituent put on, cores: its vocabulary count, n_routes), in the
order a product budget cuts them (`ORDER`).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import resource
import time
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger

from casmi.chem import hill, parse_formula
from casmi.generate.cuts import couple, emitted, single_cuts, standardise

RDLogger.DisableLog("rdApp.*")
MIN_CORES = 5  # distinct world cores a substituent is found on to be in the vocabulary (`mmp_reach.THRESHOLDS`)
SOURCE = "exchange"
ORDER = ("seed_rank", "cores", "smiles")  # a product budget keeps the best seeds' products, common groups first
DESCENDING = (False, True, False)
CANDIDATES = {"qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "seed": pl.String, "seed_rank": pl.UInt32,
            "sub": pl.String, "cores": pl.UInt32, "n_routes": pl.UInt32}

Vocabulary = dict[str, list[tuple[str, int, int]]]  # per substituent formula: (substituent, heavy atoms, count)
SeedCut = tuple[str, str, int, str]  # core, the substituent on it, the core's heavy atoms, the core's formula


def normal(formula: str) -> str:
    """The Hill formula `mmp_reach` writes, so that formulas of any source compare with its cuts'."""
    return hill(parse_formula(formula))


def load_vocabulary(path: Path, min_cores: int = MIN_CORES) -> Vocabulary:
    """`mmp_reach`'s vocabulary table (sub, cores, n_sub, formula) by formula, substituents on fewer than
    `min_cores` cores left out."""
    vocab: Vocabulary = {}
    table = pl.read_parquet(path).filter(pl.col("cores") >= min_cores).sort("cores", "sub", descending=[True, False])
    for sub, n, count, formula in table.select("sub", "n_sub", "cores", "formula").iter_rows():
        vocab.setdefault(formula, []).append((sub, n, count))
    return vocab


@lru_cache(maxsize=4096)
def _cut(smiles: str) -> tuple[tuple[SeedCut, ...], str | None]:
    if Chem.MolFromSmiles(smiles) is None:
        return (), "does not parse"
    std = standardise(smiles)
    if std is None:
        return (), "not standardised"
    mol = Chem.MolFromSmiles(std[0])
    if mol is None:
        return (), "canonical tautomer does not parse"
    return tuple((c.core, c.subs[0], c.n_core, c.core_formula) for c in single_cuts(mol)), None


def seed_cuts(smiles: str) -> tuple[SeedCut, ...]:
    """A seed's single cuts; none for a structure that cannot be cut (`uncut` says why)."""
    return _cut(smiles)[0]


def uncut(smiles: str) -> str | None:
    """Why a seed has no cuts, None for one that is cut: it does not parse, `mmp_reach.standardise` rejects it
    (no canonical tautomer or key, or several fragments), or RDKit does not read the canonical tautomer it wrote."""
    return _cut(smiles)[1]


def exchange(seeds: Iterable[tuple[int, str, str]], formulas: Sequence[str], vocab: Vocabulary) -> list[tuple]:
    """One row per distinct product SMILES of the `seeds` (rank, name, SMILES) with one of `formulas`: (smiles,
    formula, seed, seed_rank, sub, cores, n_routes), the provenance that of the first route in `ORDER`. A product
    that is a seed's own structure is still a row: the caller knows what the query's pool holds."""
    routes = {}  # product SMILES -> [formula, seed, rank, substituent, count, routes]
    made = {}  # (core, substituent) -> product SMILES; seeds share cores
    for rank, name, smiles in sorted(seeds, key=lambda seed: seed[0]):
        cuts = seed_cuts(smiles)
        for formula in formulas:
            for (core, sub), count in emitted(cuts, vocab, formula).items():
                if (core, sub) not in made:
                    made[core, sub] = couple(core, (sub,))
                product = made[core, sub]
                if product is None:  # the pair is no molecule RDKit sanitises
                    continue
                best = routes.setdefault(product, [formula, name, rank, sub, count, 0])
                best[5] += 1
                if (rank, -count) < (best[2], -best[4]):
                    best[1:5] = name, rank, sub, count
    return [(product, *route) for product, route in routes.items()]


def ik14(smiles: str) -> str | None:
    """The first block of the standard InChIKey, the pool's candidate key; None where InChI fails."""
    mol = Chem.MolFromSmiles(smiles)
    return (Chem.MolToInchiKey(mol)[:14] or None) if mol is not None else None


def keyed(rows: list[tuple], budget: int | None = None) -> list[tuple]:
    """`exchange`'s rows as candidates, (ik14, *row): in `ORDER`, the first row of each InChIKey block, and the
    first `budget` of those. Tautomers drawn apart stay apart, as in the pool. Only the rows the budget reaches
    are keyed: InChI is the cost."""
    out, seen = [], set()
    for row in sorted(rows, key=lambda r: (r[3], -r[5], r[0])):
        if budget is not None and len(out) >= budget:
            break
        block = ik14(row[0])
        if block is not None and block not in seen:
            seen.add(block)
            out.append((block, *row))
    return out


_VOCAB: Vocabulary | None = None


def _use(vocab: Vocabulary) -> None:
    global _VOCAB
    _VOCAB = vocab


def _query(task: tuple[int, list[str], list[tuple[int, str, str]], int | None]) -> pl.DataFrame:
    qid, formulas, seeds, budget = task
    rows = [(qid, *row) for row in keyed(exchange(seeds, formulas, _VOCAB), budget)]
    return pl.DataFrame(rows, schema=CANDIDATES, orient="row")


def candidates(seeds: pl.DataFrame, formulas: pl.DataFrame, vocab: Vocabulary, workers: int,
               budget: int | None = None) -> pl.DataFrame:
    """The candidates of every query in both tables, `seeds` (qid, rank, seed_ik14, seed_smiles) and `formulas`
    (qid, formula): one row per (qid, ik14), at most `budget` per query, in `ORDER`."""
    wanted = (formulas.with_columns(pl.col("formula").map_elements(normal, return_dtype=pl.String))
              .group_by("qid").agg(pl.col("formula").unique()))
    tasks = (seeds.group_by("qid").agg(pl.struct("rank", "seed_ik14", "seed_smiles").alias("seeds"))
             .join(wanted, on="qid").sort("qid"))
    tasks = [(qid, sorted(f), [tuple(s.values()) for s in seeds_], budget) for qid, seeds_, f in tasks.iter_rows()]
    # Workers are replaced now and then: `mmp_reach` caches a formula difference per (query formula, core formula).
    with mp.get_context("forkserver").Pool(workers, _use, (vocab,), maxtasksperchild=64) as pool:
        parts = list(pool.imap_unordered(_query, tasks, chunksize=1))
    out = pl.concat(parts) if parts else pl.DataFrame(schema=CANDIDATES)
    return (out.with_columns(source=pl.lit(SOURCE)).sort("qid", *ORDER, descending=[False, *DESCENDING])
            .select("qid", "ik14", "smiles", "formula", "source", "seed", "seed_rank", "sub", "cores", "n_routes"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=Path, required=True, help="(qid, rank, seed_ik14, seed_smiles)")
    ap.add_argument("--formulas", type=Path, required=True, help="(qid, formula): the formulas products may have")
    ap.add_argument("--vocabulary", type=Path, required=True, help="mmp_reach's vocabulary.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-seeds", type=int, default=50, help="seeds used per query, best ranks first")
    ap.add_argument("--budget", type=int, help="candidates kept per query, in ORDER")
    ap.add_argument("--min-cores", type=int, default=MIN_CORES)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    started = time.monotonic()
    seeds = pl.read_parquet(args.seeds).filter(pl.col("rank") < args.n_seeds)
    out = candidates(seeds, pl.read_parquet(args.formulas), load_vocabulary(args.vocabulary, args.min_cores),
                     args.workers, args.budget)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    out.write_parquet(tmp)
    tmp.rename(args.out)
    seconds = time.monotonic() - started
    per = out.group_by("qid").len()["len"]
    spread = f"per query median {per.median():.0f}, p90 {per.quantile(.9):.0f}, max {per.max()}" if out.height else "none"
    print(f"seeds {seeds.height} over {seeds['qid'].n_unique()} queries; candidates {out.height} "
          f"({out.height / seconds:.0f}/s on {args.workers} workers), {spread}; {seconds:.0f} s; "
          f"peak RSS of the main process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
