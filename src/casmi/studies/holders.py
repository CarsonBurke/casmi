"""Holders of truths that are absent from the structure database, and the edit lists they open (toy-holders).

A truth absent from the database is in reach of holder-anchored writing when a database molecule, its
holder, carries most of it: one substituent exchange away (H1, `casmi.studies.mmp_reach.one_exchange`'s
form path: the same marked core string, at least half of the truth, with another substituent, or the same
group moved), or sharing such a marked core with any substituent (Hs, a superset of marked H1 that includes
multi-site relatives). A writer handed a holder exchanges substituents on the holder's cuts; the products at
the truth's formula are the list it must rank (the holder's edit neighbourhood).

The world is an `mmp_reach` index (default: the 2017 NP world the grammar seeds from). Strings are hashed to
u64 once and every join is on integers.

    python -m casmi.studies.holders panel --out OUT      # cuts of the eval queries' truths (RDKit once each)
    python -m casmi.studies.holders holders --out OUT    # H1 / Hs per truth, neighbourhood counts, M4 and S
    python -m casmi.studies.holders report --out OUT

Panels: `m4`, the mmp sample's post-2017 NP targets (their cuts are the sample's, `sample_cuts.parquet`), and
`s`, the eval queries of the headline pools (held out of every model's training), whose truths are cut here.
Holder identity is the world row (`seed`); a seed with the truth's own metric key never counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.eval.report import HEADLINE_POOLS, prior_score
from casmi.queries import read_queries
from casmi.studies.mmp_reach import HYDROGEN, cut_tables
from casmi.usage import Scope, process

ROOT = Path(__file__).resolve().parents[3]
MMP = ROOT / "data/tmp/mmp_20261109"
CHUNK = 100  # truths per join
MIN_CORES = 5  # vocabulary: substituents on at least this many distinct world cores (`mmp_reach --min-cores`)
# Packed formula: per element, bits for its count. A difference with a negative count is not a formula.
ELEMENTS = (("C", 8), ("H", 9), ("N", 7), ("O", 7), ("P", 4), ("S", 5), ("F", 6), ("Cl", 5), ("Br", 4), ("I", 4))


def element_counts(formula: pl.Expr) -> list[pl.Expr]:
    """Per element of ELEMENTS, its count in a Hill formula string (0 when absent)."""
    out = []
    for el, _ in ELEMENTS:
        m = formula.str.extract(rf"{el}(\d*)(?:[A-Z]|$)", 1)
        out.append(pl.when(formula.str.contains(rf"{el}(?:\d|[A-Z]|$)"))
                   .then(pl.when(m == "").then(pl.lit(1)).otherwise(m.cast(pl.Int64, strict=False))).otherwise(0)
                   .cast(pl.Int64).alias(f"_{el}"))
    return out


def pack(counts: list[pl.Expr]) -> pl.Expr:
    """One u64 per element-count vector; null if a count is negative or overflows its bits."""
    shift, out, ok = 0, pl.lit(0, dtype=pl.UInt64), pl.lit(True)
    for c, (_, bits) in zip(counts, ELEMENTS, strict=True):
        ok = ok & (c >= 0) & (c < (1 << bits))
        out = out + (c.clip(0, (1 << bits) - 1).cast(pl.UInt64) * (1 << shift))
        shift += bits
    return pl.when(ok).then(out)


def formula_code(formula: str) -> pl.Expr:
    return pack(element_counts(pl.col(formula)))


def h(col: str) -> pl.Expr:
    return pl.col(col).hash(seed=0)


def world_index(mmp: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(molecules, cuts) of the world with hashed strings. Molecules: seed, key_h, heavy, formula code, ik14 hash.
    Cuts: seed, core_h, sub_h, free_h (null at hydrogen cuts), n_core, n_sub, core formula counts."""
    mols = pl.scan_parquet(mmp / "world/mols-*.parquet").select(
        seed="id", key_h=h("key"), ik14="ik14", heavy="heavy", formula="formula").collect()
    parts = []
    for shard in sorted((mmp / "world").glob("cuts-*.parquet")):
        parts.append(pl.scan_parquet(shard).select(
            seed="id", core_h=h("core"), sub_h=h("sub"), free_h=h("free"), n_core="n_core", n_sub="n_sub",
            core_code=formula_code("core_formula")).collect())
    return mols, pl.concat(parts)


def vocabulary(mmp: Path) -> pl.DataFrame:
    """(sub_h, cores, sub_code): the world's substituents on >= MIN_CORES distinct cores at least half their molecule."""
    return (pl.scan_parquet(mmp / "vocabulary.parquet").filter(pl.col("cores") >= MIN_CORES)
            .select(sub_h=h("sub"), cores="cores", sub_code=formula_code("formula")).collect())


def one_exchange(truth_cuts: pl.DataFrame, world: pl.DataFrame, mols: pl.DataFrame, vocab: pl.DataFrame) -> pl.DataFrame:
    """(tid, seed, kind, core_h) for H1 (form path) and Hs. `truth_cuts`: tid, key_h, core_h, sub_h, free_h, n_core,
    n_sub. Marked rows need the truth's substituent in the vocabulary, as `mmp_reach.reach`'s flags do."""
    hyd = pl.lit(HYDROGEN).hash(seed=0)
    own = (truth_cuts.filter(pl.col("n_core") >= pl.col("n_sub"))
           .with_columns(in_vocab=pl.col("sub_h").is_in(vocab["sub_h"].implode()) | (pl.col("sub_h") == hyd)))
    w = world.select("seed", "core_h", w_sub="sub_h", w_core_free="free_h").join(mols.select("seed", "key_h").rename({"key_h": "seed_key"}), on="seed")
    marked = (own.select("tid", "key_h", "core_h", "sub_h", "in_vocab").join(w.select("seed", "seed_key", "core_h", "w_sub"), on="core_h")
              .filter(pl.col("seed_key") != pl.col("key_h")))
    shared = marked.select("tid", "seed", "core_h").unique().with_columns(kind=pl.lit("shared"))
    exch = (marked.filter(pl.col("in_vocab") & (pl.col("w_sub") != pl.col("sub_h")))
            .with_columns(kind=pl.when(pl.col("sub_h") == hyd).then(pl.lit("removed"))
                          .when(pl.col("w_sub") == hyd).then(pl.lit("added")).otherwise(pl.lit("exchanged")))
            .select("tid", "seed", "core_h", "kind").unique())
    moved = (own.filter((pl.col("sub_h") != hyd) & pl.col("in_vocab") & pl.col("free_h").is_not_null())
             .select("tid", "key_h", "core_h", "free_h")
             .join(w.filter(pl.col("w_core_free").is_not_null()).select("seed", "seed_key", "w_core_free", w_core="core_h"),
                   left_on="free_h", right_on="w_core_free")
             .filter((pl.col("seed_key") != pl.col("key_h")) & (pl.col("w_core") != pl.col("core_h")))
             .select("tid", "seed", "core_h", kind=pl.lit("moved")).unique())
    return pl.concat([exch, moved, shared])


def neighbourhood(holders: pl.DataFrame, world: pl.DataFrame, vocab: pl.DataFrame, truth_code: pl.DataFrame) -> pl.DataFrame:
    """Per (tid, seed): the (core, vocabulary substituent) pairs on the holder's cuts whose product has the
    truth's formula (`pairs`), and whether the truth's own (core, substituent) is one of them (`has_truth`,
    filled by the caller). `truth_code`: tid with per-element counts _C.._I of the truth's formula."""
    cols = [f"_{el}" for el, _ in ELEMENTS]
    seeds = holders.select("tid", "seed").unique()
    cuts = world.select("seed", "core_h", "core_code").unique()
    # Unpack the core formula, subtract from the truth's, repack: the substituent formula a product needs.
    shift, unpacked = 0, []
    for el, bits in ELEMENTS:
        unpacked.append(((pl.col("core_code") // (1 << shift)) % (1 << bits)).cast(pl.Int64).alias(f"c_{el}"))
        shift += bits
    need = (seeds.join(cuts, on="seed").join(truth_code, on="tid").with_columns(unpacked)
            .select("tid", "seed", "core_h", sub_code=pack([pl.col(c) - pl.col(f"c{c}") for c in cols])))
    per_code = vocab.group_by("sub_code").agg(n=pl.len())
    return need.join(per_code, on="sub_code").group_by("tid", "seed").agg(pairs=pl.col("n").sum(), cores=pl.col("core_h").n_unique())


def s_panel(args: argparse.Namespace) -> None:
    q = read_queries(args.queries).filter(pl.col("pool").is_in(list(HEADLINE_POOLS)))
    known = "|".join(el for el, _ in ELEMENTS)
    q = q.filter(pl.col("formula").str.replace_all(rf"(?:{known})\d*", "") == "")  # formulas ELEMENTS can pack
    with Scope() as scope:
        mols, cuts = cut_tables(q.select(pl.col("qid").cast(pl.UInt32).alias("id"), "smiles"), args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    mols.write_parquet(args.out / "s_mols.parquet")
    cuts.write_parquet(args.out / "s_cuts.parquet")
    (args.out / "panel.usage.json").write_text(json.dumps({"scope": scope.report(), "main": process()}, default=str))
    print(f"S: {q.height} queries, standardised {mols.height}, cuts {cuts.height}")


def holders(args: argparse.Namespace) -> None:
    with Scope() as scope:
        mols, world = world_index(args.mmp)
        vocab = vocabulary(args.mmp)
        print("world", mols.height, world.height, "vocab", vocab.height, process()["peak_rss_gb"], flush=True)
        sample = pl.read_parquet(args.mmp / "sample.parquet").filter(pl.col("group") == "target")
        panels = {
            "m4": (sample.select(tid="id", key="key", formula="formula", heavy="heavy"),
                   pl.read_parquet(args.mmp / "sample_cuts.parquet").join(sample.select("id"), on="id")),
            "s": (pl.read_parquet(args.out / "s_mols.parquet").select(tid="id", key="key", formula="formula", heavy="heavy"),
                  pl.read_parquet(args.out / "s_cuts.parquet")),
        }
        world_keys = mols["key_h"].implode()
        for name, (truths, cuts) in panels.items():
            truths = truths.with_columns(key_h=h("key"), in_world=h("key").is_in(world_keys))
            tc = cuts.select(tid="id", core_h=h("core"), sub_h=h("sub"), free_h=h("free"), n_core="n_core", n_sub="n_sub").join(
                truths.select("tid", "key_h"), on="tid")
            code = truths.select("tid", *element_counts(pl.col("formula")))
            # In chunks of truths, so that a common core's join with the world stays bounded.
            tids = truths["tid"].sort()
            hold, nb = [], []
            for lo in range(0, len(tids), CHUNK):
                part = tc.filter(pl.col("tid").is_in(tids[lo:lo + CHUNK].implode()))
                hd = one_exchange(part, world, mols, vocab)
                hold.append(hd)
                nb.append(neighbourhood(hd.filter(pl.col("kind") != "shared"), world, vocab, code))
            hold, nb = pl.concat(hold), pl.concat(nb)
            # The truth is among a holder's products when the holder carries a core the truth's own cut has with a
            # vocabulary substituent (or H): true for every marked H1 row by construction.
            hold.write_parquet(args.out / f"{name}_holders.parquet")
            nb.write_parquet(args.out / f"{name}_neighbourhood.parquet")
            truths.write_parquet(args.out / f"{name}_truths.parquet")
            print(name, truths.height, "holder rows", hold.height, process()["peak_rss_gb"], flush=True)
        pop = (pl.scan_parquet(args.db).select("ik14", "pc_literature", "pc_patents", "pc_synonyms")
               .filter(pl.col("ik14").is_in(mols["ik14"].implode())).select("ik14", prior=prior_score())
               .collect(engine="streaming").join(mols.select("seed", "ik14"), on="ik14").select("seed", "prior"))
        pop.write_parquet(args.out / "world_prior.parquet")
    (args.out / "holders.usage.json").write_text(json.dumps({"scope": scope.report(), "main": process()}, default=str))


H1 = ("removed", "added", "exchanged", "moved")


def truth_table(out: Path, name: str, queries: pl.DataFrame | None) -> pl.DataFrame:
    """Per truth: holder counts (H1 marked, H1 with moved, Hs), the best H1 holder's popularity bin, and the
    neighbourhood at the truth's formula (pairs per holder: median and smallest; summed over holders)."""
    t = pl.read_parquet(out / f"{name}_truths.parquet")
    if queries is not None:
        t = t.join(queries.select(tid=pl.col("qid").cast(pl.UInt32), pool="pool", cls="cls", nn_lib="nn_lib"), on="tid")
    hold = pl.read_parquet(out / f"{name}_holders.parquet")
    pop = pl.read_parquet(out / "world_prior.parquet").group_by("seed").agg(pl.col("prior").max())
    per = hold.group_by("tid").agg(
        h1=pl.col("seed").filter(pl.col("kind").is_in(H1[:3])).n_unique(),
        h1m=pl.col("seed").filter(pl.col("kind").is_in(H1)).n_unique(),
        hs=pl.col("seed").n_unique())
    nb = pl.read_parquet(out / f"{name}_neighbourhood.parquet").group_by("tid").agg(
        nb_med=pl.col("pairs").median(), nb_min=pl.col("pairs").min(), nb_sum=pl.col("pairs").sum())
    best = (hold.filter(pl.col("kind").is_in(H1)).join(pop, on="seed", how="left")
            .group_by("tid").agg(best_prior=pl.col("prior").max()))
    return (t.join(per, on="tid", how="left").join(nb, on="tid", how="left").join(best, on="tid", how="left")
            .with_columns(pl.col("h1", "h1m", "hs").fill_null(0),
                          best_bin=pl.col("best_prior").cut([1.5, 4.5, 8.0], labels=["0", "1", "2", "3"], left_closed=True)))


def report(args: argparse.Namespace) -> None:
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_tbl_cols(20)
    queries = read_queries(args.queries)
    reached = pl.col("h1m") > 0
    stats = [pl.len(), (pl.col("h1") > 0).mean().alias("H1"), reached.mean().alias("H1+moved"), (pl.col("hs") > 0).mean().alias("Hs"),
             pl.col("h1m").filter(reached).median().alias("holders_med"), pl.col("h1m").filter(reached).quantile(.9).alias("holders_q90"),
             (pl.col("h1m") == 1).filter(reached).mean().alias("one_holder"), (pl.col("h1m") >= 10).filter(reached).mean().alias("ge10"),
             pl.col("nb_med").filter(reached).median().alias("pairs_per_holder_med"),
             pl.col("nb_min").filter(reached).median().alias("pairs_smallest_holder_med"),
             pl.col("nb_sum").filter(reached).median().alias("pairs_all_holders_med")]
    for name, q, by in (("m4", None, ["in_world"]), ("s", queries, ["in_world", "cls"])):
        t = truth_table(args.out, name, q)
        print(f"== {name}: holders and the neighbourhood at the truth's formula ((core, substituent) pairs)")
        print(t.group_by(by).agg(stats).sort(by))
        print(f"== {name}: best H1 holder's popularity bin (H1-reached truths)")
        print(t.filter(reached).group_by(by + ["best_bin"]).len().pivot(on="best_bin", index=by, values="len", sort_columns=True).sort(by))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("panel")
    p.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    p.add_argument("--workers", type=int, default=8)
    hp = sub.add_parser("holders")
    hp.add_argument("--mmp", type=Path, default=MMP)
    hp.add_argument("--db", type=Path, default=ROOT / "data/db/structures.parquet")
    rp = sub.add_parser("report")
    rp.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    for x in (p, hp, rp):
        x.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"panel": s_panel, "holders": holders, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
