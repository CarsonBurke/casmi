"""Can the edit generator reach natural products first reported after a cutoff, from the database as of the cutoff?

Eval C3 truths are known structures deleted one at a time, so each keeps the relatives reported with it
(`casmi.studies.c3_realism`). A hidden novel truth has none of the structures reported with or after it.
Here the structure database is rolled back to a year: a target is a COCONUT/LOTUS/NPAtlas structure whose
every reference is dated `--year` or later and whose PubChem CID, if any, was assigned after `--cid-cut`;
the world is every structure with a CID at or below the cut or a reference before the year. Structures of
unknown date (no CID at or below the cut, no dated reference) are left out of the `strict` world and kept
in the `loose` one, which bound the truth from both sides. The control deletes single structures first
reported in the `--control-years` before the cutoff from the same worlds, as the eval's C3 does.

Reference years come from the DOI where the publisher encodes one (`doi_year`) and from NPAtlas's reference
year; CIDs are assigned in order of deposition, so the cut is read off the CIDs of structures of known year
(`calibrate`). Reach is `casmi.studies.c3_reach`'s: the edits run backwards from the target for one and two
steps, predecessors looked up in the world, one-step seeds verified forwards.

    python -m casmi.studies.temporal_reach years --out data/tmp/temporal/years.parquet
    python -m casmi.studies.temporal_reach reach --years data/tmp/temporal/years.parquet --out data/tmp/temporal
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import re
from pathlib import Path

import duckdb
import polars as pl

from casmi.generate.edits import EDITS
from casmi.studies.c3_reach import _verified, step
from casmi.usage import Scope, process

ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
RAW = ROOT / "data/raw"

# (DOI pattern, year from its match): publishers whose DOIs carry the year of the article.
_DOI_YEARS = (
    (r"10\.1016/j\.[a-z0-9]+\.((?:19|20)\d\d)\.", lambda m: int(m[1])),
    (r"10\.1021/acs\.[a-z]+\.(\d)([bc])\d+", lambda m: (2010 if m[2] == "b" else 2020) + int(m[1])),
    (r"10\.1021/np(9[6-9]|0\d)\d{4}[a-z+]?$", lambda m: (1900 if m[1][0] == "9" else 2000) + int(m[1])),
    (r"10\.1021/np([1-5])00\d{3}[a-z]?$", lambda m: 2009 + int(m[1])),
    (r"10\.1007/s\d{5}-0(\d\d)-", lambda m: 2000 + int(m[1])),
    (r"10\.1039/([cd])(\d)[a-z]{2}\d+", lambda m: (2010 if m[1] == "c" else 2020) + int(m[2])),
    (r"10\.3390/molecules(\d\d)\d+", lambda m: 1995 + int(m[1])),
    (r"10\.3390/md(\d\d)\d+", lambda m: 2002 + int(m[1])),
    (r"10\.1080/\d{8}\.((?:19|20)\d\d)\.\d+", lambda m: int(m[1])),
    (r"10\.1002/[a-z]+\.((?:19|20)\d\d)\d{5}$", lambda m: int(m[1])),
    (r"10\.1055/s-((?:19|20)\d\d)-", lambda m: int(m[1])),
    (r"10\.1038/ja\.((?:19|20)\d\d)\.", lambda m: int(m[1])),
)
_DOI_YEARS = tuple((re.compile(p), f) for p, f in _DOI_YEARS)


def doi_year(doi: str) -> int | None:
    """The article's year where the DOI encodes it, else None."""
    d = doi.strip().lower()
    for pattern, year in _DOI_YEARS:
        m = pattern.match(d)
        if m:
            y = year(m)
            return y if 1990 <= y <= 2026 else None
    return None


def reference_years() -> pl.DataFrame:
    """Per ik14: `min_year`, `max_year` over its dated references, `n_refs` and how many are dated (`n_dated`)."""
    lotus = (pl.scan_csv(RAW / "lotus/260413_frozen_metadata.csv.gz", infer_schema=False)
             .select(ik14=pl.col("structure_inchikey").str.slice(0, 14), doi="reference_doi"))
    coconut = (pl.scan_csv(RAW / "coconut/coconut_csv-10-2026.csv", infer_schema=False)
               .select(ik14=pl.col("standard_inchi_key").str.slice(0, 14), doi=pl.col("dois").str.split("|"))
               .explode("doi"))
    refs = pl.concat([lotus, coconut]).drop_nulls().filter(pl.col("doi") != "").unique().collect()
    dois = refs.select("doi").unique()
    dois = dois.with_columns(year=pl.col("doi").map_elements(doi_year, return_dtype=pl.Int64))
    npatlas = (pl.read_csv(RAW / "npatlas/NPAtlas_download.tsv", separator="\t", infer_schema_length=10000, quote_char=None)
               .select(ik14=pl.col("compound_inchikey").str.slice(0, 14), doi=pl.lit("npatlas"),
                       year=pl.col("original_reference_year").cast(pl.Int64)))
    refs = pl.concat([refs.join(dois, on="doi"), npatlas])
    return refs.group_by("ik14").agg(min_year=pl.col("year").min(), max_year=pl.col("year").max(), n_refs=pl.len(),
                                     n_dated=pl.col("year").is_not_null().sum())


def calibrate(years: pl.DataFrame) -> pl.DataFrame:
    """CID quantiles of the structures first reported each year (all references dated)."""
    dated = years.filter(pl.col("n_dated") == pl.col("n_refs")).lazy()
    return (pl.scan_parquet(DB).select("ik14", "cid").join(dated, on="ik14").group_by("min_year")
            .agg(pl.len(), pl.col("cid").is_null().mean().alias("no_cid"),
                 *[pl.col("cid").quantile(q).alias(f"cid_q{int(q * 100)}") for q in (0.1, 0.25, 0.5)])
            .sort("min_year").collect())


def dated_structures(years: pl.DataFrame, year: int, cid_cut: int) -> pl.DataFrame:
    """The dated NP structures with their database row and their role at the cutoff (`target`, `strict`, `loose`)."""
    con = duckdb.connect()
    con.register("y", years.to_arrow())
    d = con.execute(f"""SELECT d.ik14, first(d.smiles) AS smiles, min(d.cid) AS cid, first(d.mono) AS mono,
                               first(y.min_year) AS min_year, first(y.n_refs) AS n_refs, first(y.n_dated) AS n_dated
                        FROM read_parquet('{DB}') d JOIN y USING (ik14) GROUP BY d.ik14""").pl()
    early_cid = pl.col("cid").is_not_null() & (pl.col("cid") <= cid_cut)
    return d.with_columns(
        target=(pl.col("n_dated") == pl.col("n_refs")) & (pl.col("min_year") >= year) & ~early_cid,
        strict=early_cid | (pl.col("min_year") < year).fill_null(False))


def world_lookup(keys: pl.Series, years: pl.DataFrame, year: int, cid_cut: int) -> pl.DataFrame:
    """Per ik14 of `keys` in the database: NP and PubChem membership, a SMILES, and whether it is in the strict
    and the loose world."""
    con = duckdb.connect()
    con.register("k", pl.DataFrame({"ik14": keys.unique()}).to_arrow())
    con.register("y", years.to_arrow())
    return con.execute(f"""
        SELECT d.ik14, bool_or(d.in_coconut OR d.in_lotus) AS np, first(d.smiles) AS db_smiles,
               (min(d.cid) IS NOT NULL AND min(d.cid) <= {cid_cut}) OR coalesce(first(y.min_year) < {year}, false) AS strict,
               NOT (first(y.n_dated) IS NOT NULL AND first(y.n_dated) = first(y.n_refs) AND first(y.min_year) >= {year}
                    AND NOT (min(d.cid) IS NOT NULL AND min(d.cid) <= {cid_cut})) AS loose
        FROM read_parquet('{DB}') d JOIN k USING (ik14) LEFT JOIN y USING (ik14) GROUP BY d.ik14""").pl()


def reach(targets: pl.DataFrame, years: pl.DataFrame, year: int, cid_cut: int, n_two: int,
          workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per target (qid, group, smiles, truth_key) and world its reach class, and the verified one-step seeds.
    Two steps are tried for `n_two` targets per group among those without a one-step seed in the strict world
    (a target has thousands of two-step predecessors); the others' class is "none (two steps untried)"."""
    keys = targets.select("qid", "truth_key")

    def hits(preds: pl.DataFrame) -> pl.DataFrame:
        db = world_lookup(preds["ik14"], years, year, cid_cut)
        return preds.join(db, on="ik14").join(keys, on="qid").filter(pl.col("ik14") != pl.col("truth_key"))

    one = step(targets.select("qid", "smiles"), workers)
    h1 = hits(one)
    with mp.get_context("forkserver").Pool(workers) as pool:
        ok = pool.map(_verified, list(zip(h1["db_smiles"].to_list(), h1["edit"].to_list(), h1["truth_key"].to_list(),
                                          strict=True)), chunksize=8)
    seeds = h1.filter(pl.Series(ok, dtype=pl.Boolean))
    print(f"one step: {one.height} predecessors, {h1.height} in the database, {seeds.height} verified", flush=True)
    unreached = targets.join(seeds.filter("strict").select("qid").unique(), on="qid", how="anti")
    tried = pl.concat([g.sample(min(n_two, g.height), seed=0) for g in unreached.partition_by("group")]).select("qid")
    h2 = hits(step(one.join(tried, on="qid").select("qid", "smiles").unique(), workers)) if tried.height else h1.clear()
    per = targets.select("qid").join(tried.with_columns(tried=pl.lit(True)), on="qid", how="left")
    for world in ("strict", "loose"):
        s1 = seeds.filter(world).group_by("qid").agg(np1=pl.col("np").any())
        s2 = h2.filter(world).select("qid").unique().with_columns(two=pl.lit(True))
        per = per.join(s1, on="qid", how="left").join(s2, on="qid", how="left").with_columns(
            pl.when(pl.col("np1")).then(pl.lit("1 step, NP seed"))
            .when(pl.col("np1").is_not_null()).then(pl.lit("1 step, PubChem-only seed"))
            .when(pl.col("two").fill_null(False)).then(pl.lit("2 steps"))
            .when(pl.col("tried").fill_null(False)).then(pl.lit("none"))
            .otherwise(pl.lit("none (two steps untried)")).alias(world)).drop("np1", "two")
    return per.drop("tried"), seeds


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("years")
    y.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("reach")
    r.add_argument("--years", type=Path, required=True)
    r.add_argument("--year", type=int, default=2017)
    r.add_argument("--cid-cut", type=int, default=125_000_000)
    r.add_argument("--control-years", type=int, default=10)
    r.add_argument("--n", type=int, default=3000, help="targets, and controls, sampled")
    r.add_argument("--n-two", type=int, default=150, help="unreached targets per group tried at two steps")
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "years":
        years = reference_years()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        years.write_parquet(args.out)
        with pl.Config(tbl_rows=-1, tbl_cols=-1):
            print(calibrate(years).filter(pl.col("min_year") >= 2005))
        return

    years = pl.read_parquet(args.years)
    d = dated_structures(years, args.year, args.cid_cut)
    control = (pl.col("n_dated") == pl.col("n_refs")) & pl.col("min_year").is_between(args.year - args.control_years, args.year - 1)
    groups = {"target": d.filter("target"), "control": d.filter(control & pl.col("strict"))}
    print(f"year {args.year}, CID cut {args.cid_cut}: " + ", ".join(f"{k} {v.height}" for k, v in groups.items()), flush=True)
    sample = pl.concat([v.sample(min(args.n, v.height), seed=0).with_columns(group=pl.lit(k)) for k, v in groups.items()])
    sample = sample.with_row_index("qid").with_columns(pl.col("qid").cast(pl.Int64), truth_key=pl.col("ik14"))
    scope = Scope()
    per, seeds = reach(sample, years, args.year, args.cid_cut, args.n_two, args.workers)
    per = sample.rename({"strict": "known_at_cut"}).join(per, on="qid")
    args.out.mkdir(parents=True, exist_ok=True)
    per.write_parquet(args.out / "reach.parquet")
    seeds.write_parquet(args.out / "seeds.parquet")
    with pl.Config(tbl_rows=-1):
        for world in ("strict", "loose"):
            print(per.group_by("group", world).len().with_columns(share=pl.col("len") / pl.col("len").sum().over("group"))
                  .sort("group", world))
        print(seeds.join(sample.select("qid", "group"), on="qid").filter("strict")
              .group_by("group", pl.col("edit").map_elements(lambda i: EDITS[i].name, return_dtype=pl.String).alias("edit"))
              .agg(pl.col("qid").n_unique().alias("targets")).sort("group", "targets", descending=[False, True]))
    # The pool's workers are the forkserver's children, which RUSAGE_CHILDREN never sees: the job's cgroup counts them.
    print(f"usage: main {process()}, job scope {scope.report()}", flush=True)


if __name__ == "__main__":
    main()
