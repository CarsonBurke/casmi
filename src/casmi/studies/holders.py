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

import numpy as np
import polars as pl

from casmi.eval.report import HEADLINE_POOLS, prior_score
from casmi.queries import read_queries
from casmi.spectra import LIBRARY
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
PAIR_CHUNK = 200_000


def similarity(args: argparse.Namespace) -> None:
    """Morgan Tanimoto (`casmi.chem.morgan_cache`, database SMILES) of every H1 (truth, holder) pair."""
    from casmi.chem import morgan_cache, pack_morgan

    with Scope() as scope:
        world = pl.scan_parquet(args.mmp / "world/mols-*.parquet").select(seed="id", smiles="smiles").collect()
        sample = pl.read_parquet(args.mmp / "sample.parquet").select(tid="id", smiles="smiles")
        q = read_queries(args.queries).select(tid=pl.col("qid").cast(pl.UInt32), smiles="smiles")
        cache = morgan_cache()
        for name, truths in (("m4", sample), ("s", q)):
            pairs = (pl.read_parquet(args.out / f"{name}_holders.parquet").filter(pl.col("kind").is_in(H1))
                     .select("tid", "seed").unique().sort("tid", "seed"))
            t = truths.join(pairs.select("tid").unique(), on="tid")
            w = world.join(pairs.select("seed").unique(), on="seed")
            rows = cache.rows(pl.concat([t["smiles"], w["smiles"]]), args.workers)
            idx, _, off = cache.arrays()
            t_row = dict(zip(t["tid"], rows[: t.height], strict=True))
            w_row = dict(zip(w["seed"], rows[t.height:], strict=True))
            a_all = pairs["tid"].replace_strict(t_row, return_dtype=pl.Int64).to_numpy()
            b_all = pairs["seed"].replace_strict(w_row, return_dtype=pl.Int64).to_numpy()
            tc = np.empty(pairs.height)
            for lo in range(0, pairs.height, PAIR_CHUNK):
                a = pack_morgan(idx, off, a_all[lo:lo + PAIR_CHUNK])
                b = pack_morgan(idx, off, b_all[lo:lo + PAIR_CHUNK])
                inter = np.bitwise_count(a & b).sum(1, dtype=np.int32)
                union = np.bitwise_count(a).sum(1, dtype=np.int32) + np.bitwise_count(b).sum(1, dtype=np.int32) - inter
                tc[lo:lo + PAIR_CHUNK] = inter / np.maximum(union, 1)
            pairs.with_columns(tc=pl.Series(tc, dtype=pl.Float32)).write_parquet(args.out / f"{name}_h1_tanimoto.parquet")
            print(name, pairs.height, process()["peak_rss_gb"], flush=True)
    (args.out / "similarity.usage.json").write_text(json.dumps({"scope": scope.report(), "main": process()}, default=str))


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


COUNT_EDGES = (1.5, 4.5, 19.5, 99.5)  # H1 holders per truth: 1 / 2-4 / 5-19 / 20-99 / 100+
TC_EDGES = (0.6, 0.7, 0.8, 0.9)  # the best H1 holder's Morgan Tanimoto to the truth


def strata(out: Path, name: str) -> pl.DataFrame:
    """(tid, stratum): H1 holder count bin x best-holder Tanimoto bin, for H1-reached truths."""
    t = pl.read_parquet(out / f"{name}_h1_tanimoto.parquet").group_by("tid").agg(n=pl.len(), best=pl.col("tc").max())
    return t.select("tid", stratum=pl.concat_str(pl.col("n").cut(list(COUNT_EDGES)).cast(pl.String), pl.lit(" tc "),
                                                 pl.col("best").cut(list(TC_EDGES)).cast(pl.String)))


def transfer_weights(out: Path, tids: pl.Series, m4_tids: pl.Series | None = None) -> pl.DataFrame:
    """(tid, w): S truths `tids` post-stratified to the (holder count, best Tanimoto) distribution of the M4
    truths `m4_tids` (default all); weights sum to 1. Strata M4 occupies but `tids` do not are dropped (their
    M4 share is reported)."""
    m4 = strata(out, "m4")
    if m4_tids is not None:
        m4 = m4.filter(pl.col("tid").is_in(m4_tids.implode()))
    m4 = m4.group_by("stratum").agg(m4=pl.len()).with_columns(m4=pl.col("m4") / pl.col("m4").sum())
    s = strata(out, "s").filter(pl.col("tid").is_in(tids.implode()))
    s = s.join(s.group_by("stratum").agg(ns=pl.len()), on="stratum").join(m4, on="stratum", how="left")
    lost = m4.join(s.select("stratum").unique(), on="stratum", how="anti")["m4"].sum()
    print(f"M4 strata without S truths: share {lost:.3f}")
    s = s.with_columns(w=pl.col("m4").fill_null(0) / pl.col("ns"))
    return s.select("tid", w=pl.col("w") / pl.col("w").sum())


def indexed_seeds(mmp: Path, analog_index: Path, library: Path) -> pl.DataFrame:
    """World seeds whose metric key is a `library` structure with a spectrum in `analog_index` (either mode)."""
    from casmi.analogs import MODES, AnalogIndex
    from casmi.data.library import reference_structures

    index = AnalogIndex.published(analog_index)
    mols = np.unique(np.concatenate([np.load(index.path / m / "mols.npy") for m in MODES]))
    lib = reference_structures(["mol_id", "key"], library).filter(pl.col("mol_id").is_in(pl.Series(mols).implode()))
    return pl.scan_parquet(mmp / "world/mols-*.parquet").select(seed="id", key="key").join(lib.lazy(), on="key").select("seed").collect()


HITS = (1, 10, 25, 100, 1000)
INDEXED_EDGES = (0.5, 1.5, 4.5)  # H1 holders with an indexed library spectrum: 0 / 1 / 2-4 / 5+
INDEXED_BINS = ["0", "1", "2-4", "5+"]


def hit_exprs() -> dict[int, pl.Expr]:
    return {k: (pl.col("rank") <= k).fill_null(False).cast(pl.Float64) for k in HITS}


def weighted(best: pl.DataFrame) -> dict[str, float]:
    """Hit rates and the median of `rank` under the weights `w` (null rank = not retrieved, sorted last)."""
    out = {f"hit@{k}": round(best.select((e * pl.col("w")).sum()).item(), 3) for k, e in hit_exprs().items()}
    out["median"] = best.sort("rank", nulls_last=True).select(pl.col("rank").filter(pl.col("w").cum_sum() >= 0.5).first()).item()
    return out


def cell_transfer(best: pl.DataFrame, m4: pl.DataFrame) -> tuple[dict[str, float], float]:
    """Hit rates of S truths `best` (stratum, indexed, rank) transferred to M4 cells `m4` (stratum, indexed, mass):
    the sum over cells of mass x S hit rate in the cell; a cell with no S truth takes the S rate pooled over strata
    for its indexed bin. Also returns the M4 mass of such cells."""
    hit = hit_exprs()
    cell = best.group_by("stratum", "indexed").agg(*(e.mean().alias(f"hit@{k}") for k, e in hit.items()))
    pooled = best.group_by("indexed").agg(*(e.mean().alias(f"p@{k}") for k, e in hit.items()))
    full = m4.join(cell, on=["stratum", "indexed"], how="left").join(pooled, on="indexed", how="left")
    empty = full.filter(pl.col("hit@1").is_null())["mass"].sum()
    full = full.with_columns(*(pl.col(f"hit@{k}").fill_null(pl.col(f"p@{k}")) for k in HITS))
    return {f"hit@{k}": round(full.select((pl.col("mass") * pl.col(f"hit@{k}")).sum()).item(), 3) for k in HITS}, empty


def route_table(args: argparse.Namespace) -> None:
    """Best-H1-holder rank per S truth for each route, raw and transferred to M4.

    A route is name:path:rank_column. A file with a `seed` column ranks (tid, seed) rows: the best H1 holder is
    the minimum over the tid's H1 seeds; a file without one holds that best rank per tid.

    Two transfers. `transfer_weights` post-stratifies S to M4's (holder count x best Tanimoto) mix. The second
    also splits each stratum by how many H1 holders have a spectrum in the analog index (`indexed_seeds`; bins
    `INDEXED_BINS`): S truths are library compounds whose relatives are too (S .88 have one, M4 .36), and a library
    holder is better placed by every route (spectral analogs need one; the inverse model trained on library
    structures). Its figure is the sum over M4 cells of mass x S hit rate in the cell, an S cell without truths
    taking the S rate pooled over strata for its indexed bin."""
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_tbl_cols(20)
    queries = read_queries(args.queries).select(tid=pl.col("qid").cast(pl.UInt32), cls="cls")
    h1 = pl.read_parquet(args.out / "s_holders.parquet").filter(pl.col("kind").is_in(H1)).select("tid", "seed").unique()
    reached = h1.select("tid").unique().join(queries, on="tid").filter(pl.col("cls") != "C1")
    m4_tids = None
    if args.m4_unreached:  # toy-unlisted's (b): absent targets the one-edit grammar does not reach
        m4_tids = pl.read_parquet(args.mmp / "sample.parquet").filter((pl.col("group") == "target") & ~pl.col("grammar"))["id"]
    w = transfer_weights(args.out, reached["tid"], m4_tids)
    indexed = indexed_seeds(args.mmp, args.analog_index, args.library)

    def indexed_tids(name: str) -> pl.DataFrame:
        held = pl.read_parquet(args.out / f"{name}_holders.parquet").filter(pl.col("kind").is_in(H1))
        on = held.join(indexed, on="seed").group_by("tid").agg(n_indexed=pl.col("seed").n_unique())
        return (strata(args.out, name).join(on, on="tid", how="left")
                .with_columns(indexed=pl.col("n_indexed").fill_null(0).cut(list(INDEXED_EDGES), labels=INDEXED_BINS)))

    m4_cells = indexed_tids("m4")
    if m4_tids is not None:
        m4_cells = m4_cells.filter(pl.col("tid").is_in(m4_tids.implode()))
    m4 = m4_cells.group_by("stratum", "indexed").agg(n=pl.len()).with_columns(mass=pl.col("n") / pl.col("n").sum())
    s_cells = indexed_tids("s")
    print("indexed H1 holders, share of truths per bin:",
          {"M4": dict(m4_cells["indexed"].value_counts(normalize=True).sort("indexed").iter_rows()),
           "S": dict(s_cells.join(reached, on="tid")["indexed"].value_counts(normalize=True).sort("indexed").iter_rows())})
    pop = truth_table(args.out, "s", None).select("tid", "best_bin")
    hit = hit_exprs()
    for spec in args.routes:
        name, path, col = spec.split(":")
        f = pl.read_parquet(path)
        if "seed" in f.columns:
            r = f.select(pl.col("tid").cast(pl.UInt32), pl.col("seed").cast(pl.UInt32), rank=pl.col(col)).join(h1, on=["tid", "seed"])
            per = r.group_by("tid").agg(pl.col("rank").min())
        else:
            per = f.select(pl.col("tid").cast(pl.UInt32), rank=pl.col(col).cast(pl.Float64))
        best = reached.join(per, on="tid", how="left").join(w, on="tid").join(pop, on="tid", how="left").join(s_cells, on="tid")
        print(f"== {name} ({col}): best H1 holder rank, C2/C3 H1-reached S truths (n {best.height}; null = not retrieved)")
        print(best.group_by("cls").agg(pl.len(), pl.col("rank").median().alias("median"), *(e.mean().alias(f"hit@{k}") for k, e in hit.items())).sort("cls"))
        print("raw, by the best H1 holder's popularity bin and by whether a holder is indexed:")
        for by in ("best_bin", "indexed"):
            print(best.group_by(by).agg(pl.len(), *(hit[k].mean().alias(f"hit@{k}") for k in (1, 10, 25, 100))).sort(by))
        print("post-stratified (count x Tanimoto):", weighted(best))
        rates, empty = cell_transfer(best, m4)
        print(f"post-stratified (count x Tanimoto x indexed holders; M4 mass of empty S cells {empty:.3f}):", rates)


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
    tp = sub.add_parser("routes")
    tp.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    tp.add_argument("--mmp", type=Path, default=MMP)
    tp.add_argument("--analog-index", type=Path, default=ROOT / "data/eval/analog_index")
    tp.add_argument("--library", type=Path, default=LIBRARY)
    tp.add_argument("--m4-unreached", action="store_true", help="transfer to M4 targets the one-edit grammar does not reach")
    tp.add_argument("routes", nargs="+", help="name:path:rank_column")
    sp = sub.add_parser("similarity")
    sp.add_argument("--mmp", type=Path, default=MMP)
    sp.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    sp.add_argument("--workers", type=int, default=8)
    rp = sub.add_parser("report")
    rp.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    for x in (p, hp, sp, rp, tp):
        x.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"panel": s_panel, "holders": holders, "similarity": similarity, "report": report, "routes": route_table}[args.cmd](args)


if __name__ == "__main__":
    main()
