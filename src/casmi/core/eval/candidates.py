"""Candidate retrieval: every database structure within a ppm window of each query's neutral mass.

Queries come from the eval splits (or the test set). The query mass is the median neutral mass
implied by its spectra's precursor m/z and adducts. Candidates from PubChem ∪ COCONUT ∪ LOTUS and
the reference library (`casmi.data.library`) use standard InChIKey14 rows. The signed drawing catalogue adds
separate row IDs for alternate exact scoring identities. The competition's metric key (the
InChIKey14 of the RDKit tautomer-canonical form) is expensive, so it is computed only where needed:
to label the truth (rows at the true mass) and, later, to merge tautomers within a ranked shortlist.

    uv run python -m casmi.eval.candidates --queries data/splits/queries.parquet --out data/eval/candidates.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from casmi import chem
from casmi.cache import CACHE
from casmi.chem import parse_adduct, parse_formula
from casmi.data.catalogue_variants import FILENAME, DrawingVariants
from casmi.data.library import reference_structures
from casmi.exclusions import Exclusions
from casmi.queries import read_queries
from casmi.structure.digests import skeletons

ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
# The parquet key cache that `metric_keys` read until 2026-11-21, superseded by `chem.MetricKeys` (which holds its rows).
# Only scripts that record its parts as provenance or extend it directly still name it; new code calls `metric_keys`.
LEGACY_KEY_CACHE = CACHE / "metric_keys_nostereo"


def query_masses(queries: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """Median neutral mass per query from its spectra (`spectra` holds spectrum-store row indices), by qid."""
    adducts = {a: parse_adduct(a) for a in meta["adduct"].unique().to_list()}
    rows = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "idx"})
    sel = meta.with_row_index("idx").join(rows, on="idx").select("qid", "adduct", "precursor_mz")
    neutral = [adducts[a].neutral_mass(mz) for a, mz in zip(sel["adduct"].to_list(), sel["precursor_mz"].to_list(), strict=True)]
    return (
        sel.with_columns(pl.Series("neutral", neutral))
        .group_by("qid")
        .agg(pl.col("neutral").median().alias("query_mass"))
        .sort("qid")
    )


# Pools whose precursor m/z are mostly theoretical values (library records computed from the
# structure: |error| < 0.1 ppm for 25 % of pub spectra) rather than measurements.
EXACT_PRECURSOR_POOLS = ("pub",)
# Pools measured on the test instrument, whose query-mass errors stand in for the exact ones.
MEASURED_POOLS = ("np", "e180")


def eval_masses(queries: pl.DataFrame, meta: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Query masses for the eval (qid, query_mass): `query_masses`, except that queries of
    `EXACT_PRECURSOR_POOLS` get their truth's mass shifted by a ppm error drawn from the test
    instrument's query-mass errors (`MEASURED_POOLS`). Their recorded precursors would otherwise put the
    truth within 0.5 ppm in half the queries (an eighth on the test instrument), making mass evidence
    far stronger than on the test. `queries` has qid, pool, mass (the truth's neutral mass), spectra.
    """
    masses = query_masses(queries, meta).join(queries.select("qid", "pool", "mass"), on="qid").sort("qid")
    measured = masses.filter(pl.col("pool").is_in(MEASURED_POOLS))
    errors = ((measured["query_mass"] - measured["mass"]) / measured["mass"] * 1e6).to_numpy()
    exact = masses["pool"].is_in(EXACT_PRECURSOR_POOLS).to_numpy()
    draw = np.random.default_rng(seed).choice(errors, size=len(masses))
    query_mass = np.where(exact, masses["mass"].to_numpy() * (1 + draw * 1e-6), masses["query_mass"].to_numpy())
    return masses.select("qid", pl.Series("query_mass", query_mass))


def metric_keys(smiles: list[str], workers: int, *, store: Path | None = None,
                counts: dict[str, int] | None = None, require_cached: bool = False) -> pl.DataFrame:
    """(smiles, key) of each distinct entry of `smiles`: metric keys (null where RDKit gives none) from the
    project-wide key store (`casmi.chem.metric_keys`), or from the `chem.MetricKeys` store at `store` (another
    checkout's shared one, say). Optional `counts` records hits and misses for
    the distinct SMILES at the store lookup."""
    want = pl.Series("smiles", smiles, dtype=pl.String).drop_nulls().unique()
    keys = chem.MetricKeys(store).keys(want.to_list(), workers, counts=counts, require_cached=require_cached)
    return pl.DataFrame({"smiles": want, "key": pl.Series(keys, dtype=pl.Binary).cast(pl.String)}).with_columns(
        key=pl.when(pl.col("key") != "").then("key"))


BUCKET = 100.0  # mass buckets per Da for window joins


def window_buckets(windows: pl.DataFrame) -> pl.DataFrame:
    """Expand (lo, hi) mass windows into the integer buckets they overlap (column `bucket`).

    A range join of many windows against the 91M-row DB is super-linear in DuckDB; joining on the
    bucket is a hash join in one scan, followed by the exact window filter.
    """
    return windows.with_columns(
        pl.int_ranges((pl.col("lo") * BUCKET).floor().cast(pl.Int64), (pl.col("hi") * BUCKET).floor().cast(pl.Int64) + 1)
        .alias("bucket")
    ).explode("bucket", empty_as_null=False)


def retrieve(
    masses: pl.DataFrame, ppm: float, library: pl.DataFrame, threads: int = 16, *, database: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """DB rows (one per query × ik14) and library rows within `ppm` of each query mass."""
    q = masses.with_columns(lo=pl.col("query_mass") * (1 - ppm * 1e-6), hi=pl.col("query_mass") * (1 + ppm * 1e-6))
    with duckdb.connect(config={"threads": threads}) as con:
        con.register("q", window_buckets(q).to_arrow())
        con.register("lib", library.to_arrow())
        db = con.execute(f"""
            SELECT q.qid, d.*
            FROM read_parquet(?) d JOIN q ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = q.bucket
            WHERE d.mono BETWEEN q.lo AND q.hi
        """, [str(DB if database is None else database)]).pl()
        lib = con.execute(f"""
            SELECT q.qid, l.smiles, l.formula, l.mono, l.lib_mol_id
            FROM lib l JOIN q ON CAST(floor(l.mono * {BUCKET}) AS BIGINT) = q.bucket
            WHERE l.mono BETWEEN q.lo AND q.hi
        """).pl()
    return db, lib


def _hill(formula: str | None) -> str | None:
    """Canonical neutral Hill string, so formulas written by different sources compare equal."""
    try:
        counts = parse_formula(formula)
    except (ValueError, TypeError):
        return None
    order = sorted(counts, key=lambda e: (e != "C", e != "H", e)) if "C" in counts else sorted(counts)
    return "".join(f"{e}{counts[e] if counts[e] != 1 else ''}" for e in order if counts[e])


def label_truth(rows: pl.DataFrame, truth: pl.DataFrame, workers: int) -> pl.Series:
    """`is_true` for (qid, smiles, formula) rows given truth (qid, true_key, true_formula, true_smiles).

    Exact and cheap: the metric key (tautomer canonicalisation, ~ms per structure) is computed only for
    rows sharing the truth's formula and skeleton (`casmi.structure.skeleton`), both of which every tautomer
    shares. The skeleton is a prefilter only: a structure with an id in the structure stores reads its stored one;
    the rest (most generated candidates) get `skeleton_digest` on the spot, for the same-formula rows alone, and
    are not added to the stores. A structure with no skeleton (RDKit cannot parse it) matches nothing.
    """
    forms = pl.concat([rows["formula"], truth["true_formula"]]).unique().drop_nulls()
    hill = pl.DataFrame({"formula": forms, "hill": [_hill(f) for f in forms.to_list()]})
    truth = truth.join(hill.rename({"formula": "true_formula", "hill": "true_hill"}), on="true_formula")
    r = (rows.select("qid", "smiles", "formula").with_row_index("row").join(hill, on="formula", how="left")
         .join(truth, on="qid"))
    same_formula = r.filter(pl.col("hill") == pl.col("true_hill"))
    # One lookup for both sides: each costs a pass over the structure store's index.
    uniq = pl.concat([same_formula["smiles"], truth["true_smiles"]]).unique().drop_nulls()
    skel = pl.DataFrame({"smiles": uniq, "skel": skeletons(uniq.to_list(), workers, extend=False)})
    near = (same_formula.join(skel, on="smiles")
            .join(skel.rename({"smiles": "true_smiles", "skel": "true_skel"}), on="true_smiles")
            .filter((pl.col("skel") == pl.col("true_skel")) & (pl.col("skel") != 0)))
    print(f"truth labelling: {same_formula.height} same-formula rows, {near.height} same-skeleton rows", flush=True)
    keys = metric_keys(near["smiles"].unique().to_list(), workers)
    hit = near.join(keys, on="smiles", how="left").filter(pl.col("key") == pl.col("true_key"))["row"]
    return pl.Series("is_true", np.isin(np.arange(rows.height), hit.to_numpy()))


def library_structures(exclude_mols: np.ndarray | None = None) -> pl.DataFrame:
    """Reference-library structures (`casmi.data.library`: lib_mol_id, smiles, formula, mono, train_ik14s), minus
    `exclude_mols`."""
    structures = reference_structures(["mol_id", "key", "smiles", "formula", "mass", "train_ik14s"])
    if exclude_mols is not None:
        structures = structures.filter(~pl.col("mol_id").is_in(exclude_mols.tolist()))
    return structures.select("smiles", "formula", pl.col("mass").alias("mono"), pl.col("mol_id").alias("lib_mol_id"),
                             "train_ik14s", lib_metric_key="key")


def drawing_variants(path: Path | None = None, *, database: Path | None = None) -> DrawingVariants | None:
    """Open the signed companion when installed. An explicit path is required to exist."""
    database = DB if database is None else database
    candidate = path or database.with_name(FILENAME)
    if path is None and not candidate.exists():
        return None
    return DrawingVariants(candidate, database, data=database.parent.parent)


def alternate_candidates(
    masses: pl.DataFrame, variants: DrawingVariants, ppm: float, workers: int, exclusions: Exclusions | None,
) -> pl.DataFrame:
    """Alternate drawings in the same precursor windows, with real source evidence and distinct row IDs."""
    resolved = variants.windows(masses, ppm, workers=workers)
    if exclusions is not None and not exclusions.absent.is_empty():
        absent = exclusions.absent.select(pl.col("qid").cast(resolved.schema["qid"]), metric_key="key")
        resolved = resolved.join(absent, on=["qid", "metric_key"], how="anti")
    # The decimal namespace cannot collide with the all-uppercase 14-letter InChIKey block.
    # The source Parquet row ordinal is unique and stable within its signed release.
    return resolved.with_columns(
        ik14=pl.concat_str(pl.lit("v"), pl.col("drawing_row").cast(pl.String).str.zfill(13)),
        in_coconut=pl.col("provenance").list.eval(pl.element().struct.field("source") == "coconut").list.any(),
    ).rename({"provenance": "variant_provenance"}).drop("drawing_row")


def build_candidates(
    masses: pl.DataFrame, library: pl.DataFrame, ppm: float, threads: int = 16,
    exclusions: Exclusions | None = None, *, database: Path | None = None,
    variants: DrawingVariants | None = None,
) -> pl.DataFrame:
    """Retrieve every primary, library and admitted alternate drawing within `ppm` of neutral query mass.

    The scorer's `(qid, ik14)` is a row key. Alternates carry an independent signed row identifier plus their
    real source and metric keys. Library evidence is exact-metric-key joined for alternate rows.
    """
    database = DB if database is None else database
    if variants is not None and variants.database != database.resolve():
        raise ValueError("candidate retrieval and drawing variants refer to different databases")
    db, lib = retrieve(masses, ppm, library.drop("train_ik14s"), threads, database=database)
    if exclusions is not None:
        lib = exclusions.library(lib)
        db = db.filter(~exclusions.absent_rows(db, threads))
        lib = lib.filter(~exclusions.absent_rows(lib, threads))
    aliases = lib.join(library.select("lib_mol_id", "train_ik14s"), on="lib_mol_id").explode(
        "train_ik14s", empty_as_null=False,
    ).rename({"train_ik14s": "ik14"})
    extensions = []
    if variants is not None:
        alternate = alternate_candidates(masses, variants, ppm, threads, exclusions)
        measured = library.select("lib_mol_id", "lib_metric_key")
        exact = (lib.select("qid", "lib_mol_id").join(measured, on="lib_mol_id", validate="m:1")
                 .rename({"lib_metric_key": "metric_key"}).drop_nulls("metric_key")
                 .sort("lib_mol_id").unique(["qid", "metric_key"], keep="first"))
        extensions.append(alternate.join(exact, on=["qid", "metric_key"], how="left", validate="m:1"))
        transferred = alternate.select("qid", ik14="source_ik14", lib_metric_key="metric_key").unique()
        aliases = (aliases.join(measured, on="lib_mol_id", validate="m:1")
                   .join(transferred, on=["qid", "ik14", "lib_metric_key"], how="anti"))
    lib = aliases.unique(["qid", "ik14"], keep="first")
    cands = db.drop("cid").join(lib.select("qid", "ik14", "lib_mol_id"), on=["qid", "ik14"], how="left")
    lib_only = lib.join(db.select("qid", "ik14"), on=["qid", "ik14"], how="anti").unique(["qid", "lib_mol_id"], keep="first")
    cands = pl.concat([cands, lib_only.select("qid", "ik14", "smiles", "formula", "mono", "lib_mol_id"), *extensions],
                      how="diagonal_relaxed")
    return (
        cands.with_columns(pl.col("lib_mol_id").is_not_null().alias("in_library"))
        .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus"))
        .with_columns(pl.col(c).fill_null(0) for c in ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms"))
        .join(masses, on="qid")
    )


def dedupe_tautomers(rows: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
    """Keep the best-scored row per (qid, metric key), as the metric merges tautomers; rows whose
    SMILES RDKit cannot key are dropped. Meant for shortlists: keys cost ~ms per structure."""
    keys = metric_keys(rows["smiles"].unique().to_list(), workers)
    return (rows.join(keys, on="smiles", how="left").drop_nulls("key")
            .sort(score, descending=True, nulls_last=True).unique(["qid", "key"], keep="first", maintain_order=True)
            .sort("qid", score, descending=[False, True], nulls_last=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    companion = ap.add_mutually_exclusive_group()
    companion.add_argument("--drawing-variants", type=Path, help="authenticated alternate drawing catalogue")
    companion.add_argument("--no-drawing-variants", action="store_true", help="replay the primary catalogue only")
    ap.add_argument("--relabel", action="store_true", help="recompute is_true on an existing --out table")
    args = ap.parse_args()
    t0 = time.time()

    def phase(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    queries = read_queries(args.queries)
    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet", columns=["adduct", "precursor_mz"])
    masses = eval_masses(queries, meta)
    truth = queries.select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                           pl.col("smiles").alias("true_smiles"))
    c3 = queries.filter(pl.col("cls") == "C3")["qid"]
    if args.relabel:
        cands = pl.read_parquet(args.out).drop("is_true")
        phase(f"loaded {cands.height} rows")
        cands = cands.with_columns(label_truth(cands, truth, args.workers))
        phase("labelled")
        cands = cands.filter(~(pl.col("qid").is_in(c3.to_list()) & pl.col("is_true")))
        cands.write_parquet(args.out)
        summarize(cands, queries)
        return

    # Library structures whose spectra are withheld (C2/C3 held-out molecules) are excluded: in the
    # test, class-2/3 structures reach the candidate list only through the databases.
    library = library_structures(np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    phase("loaded inputs")
    variants = None if args.no_drawing_variants else drawing_variants(args.drawing_variants)
    cands = build_candidates(masses, library, args.ppm, threads=args.workers, variants=variants)
    phase(f"retrieved {cands.height} rows")
    cands = cands.with_columns(label_truth(cands, truth, args.workers))
    phase("labelled")
    # C3: the true structure (every tautomeric form of it) is absent from every database and the library.
    cands = cands.filter(~(pl.col("qid").is_in(c3.to_list()) & pl.col("is_true")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.sort("qid", "ik14").write_parquet(args.out)
    phase("written")
    summarize(cands, queries)


def summarize(cands: pl.DataFrame, queries: pl.DataFrame) -> None:
    per_q = cands.group_by("qid").agg(pl.len().alias("n"), pl.col("is_true").any().alias("hit"),
                                      pl.col("is_true").sum().alias("true_rows"))
    summary = queries.select("qid", "pool", "cls").join(per_q, on="qid", how="left").with_columns(
        pl.col("n").fill_null(0), pl.col("hit").fill_null(False)
    )
    print(summary.group_by("pool", "cls").agg(
        pl.len().alias("queries"), pl.col("hit").mean().alias("recall"),
        pl.col("n").median().alias("median_cands"), pl.col("n").quantile(0.9).alias("p90_cands"),
        pl.col("n").max().alias("max_cands"), pl.col("true_rows").mean().alias("true_rows"),
    ).sort("pool", "cls"))


if __name__ == "__main__":
    main()
